"""Separate history retention, fusion workspace, attention sparsity and circular layout."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from PIL import Image
from round13_indoor import ROOT,read,save,digest,STAGE1,LORA,require
from round13_timing import compute_pids
from round15_trace import SOURCE
from round15_ring import create,segment
from round14_edge import protocol as reference

OUT=ROOT/"runs/round15/ablation"
ARMS=["s18","s18_drop","s18_pair","s18_both","d18_both","dense12","o12","paired12"]
ORDER=ARMS+ARMS[::-1]
TOKENS={a:(73728 if a=="d18_both" else 4608 if a.startswith("s18") else
           12288 if a=="dense12" else 768) for a in ARMS}
MIB=2**20


def protocol():
    p=reference()
    return dict(code=digest(__file__),ring=digest(Path(__file__).with_name("round15_ring.py")),
                upstream=digest(SOURCE),reference=p,order=ORDER,tokens=TOKENS,
                warm=2,precision="FP32",labels=False,text=False,calibration=False,
                design="Same weights. 18 views: remove unused history refs and/or replace merge only. "
                       "Short support: order opposite histories in pairs. Reverse replication. "
                       "Peak allocated and elapsed from cached PNG through CPU class IDs.")


def reduce_pairs(logs,t):
    require(logs.shape==(1,18,8,512,512),"Expected indoor two-pass canvas")
    values=t.empty((1,8,512,9,512),device="cuda",dtype=t.float32)
    for j in range(9):
        # Always align reverse views before averaging. Never materialize all 18 on device.
        a=t.from_numpy(logs[:,j]).cuda().softmax(1)
        b=t.from_numpy(logs[:,17-j]).cuda().softmax(1)
        values[:,:,:,j,:].copy_(a.add_(b).mul_(.5))
        del a,b
    out=t.zeros((1,8,512,1024),device="cuda",dtype=t.float32)
    cols=t.arange(0,513,64,device="cuda")[:,None]+t.arange(512,device="cuda")[None,:]
    idx=cols.reshape(1,1,1,-1).expand(1,8,512,-1)
    out.scatter_add_(3,idx,values.view(1,8,512,-1))
    return out[0].cpu().numpy()


def conventional(s,name,path,t):
    # Reproduce the R14 predictor up to the raw labels. The original zero-budget
    # fuse is kept for identical work following the measured merge.
    from indoor_geometry import semantic_starts
    from indoor_seam_i3 import base_coverage,fuse
    from utils.tools import merge_width_scatter_np
    drop=name.endswith(("drop","both"))
    tiled=name.endswith(("pair","both"))
    s.trace.clear()
    for key in s.audit:
        s.audit[key]=0
    with Image.open(path) as pil:
        rgb=np.asarray(pil.convert("RGB")).copy()
    x=((t.from_numpy(rgb).permute(2,0,1).float()/255-s.mean)/s.std).cuda()
    logs=np.empty((1,18,8,512,512),np.float32)
    contexts=[]
    bank=s.model.memory_bank
    starts=semantic_starts()
    for direction,order in enumerate((starts,list(reversed(starts)))):
        bank._init_output_dict_source()
        labels={}
        for j,col in enumerate(order):
            out=s.model(j,x[:,:,col:col+512].unsqueeze(0).contiguous(),historical_pseudo_labels=labels or None)
            pred=out[0] if isinstance(out,(tuple,list)) else out
            labels[j]=pred.argmax(1).detach()
            logs[0,direction*9+j]=pred[0].float().cpu().numpy()
        if not drop:
            contexts.append(({k:v for k,v in bank.output_dict_source["frame_outputs"].items() if k>0},
                             {k:v for k,v in labels.items() if k>0}))
    bank._init_output_dict_source()
    if drop:
        del labels
    cuda=t.cuda
    cuda.synchronize()
    pre=cuda.memory_allocated()
    forward_peak=cuda.max_memory_allocated()
    cuda.reset_peak_memory_stats()
    if tiled:
        sums=reduce_pairs(logs,t)
    else:
        sums=merge_width_scatter_np(logs,(512,1024),512,64,2,"cuda",True)[0]
    cuda.synchronize()
    merge_peak=cuda.max_memory_allocated()
    probs=(sums/np.maximum(sums.sum(0,keepdims=True),1e-8)).astype(np.float16)
    hard=sums.argmax(0).astype(np.uint8)
    del logs,sums
    _,predicted,_=fuse(probs,hard,[],base_coverage())
    require(np.array_equal(hard,predicted),"Zero-budget drift")
    return predicted,dict(before_merge=pre,forward_peak=forward_peak,merge_peak=merge_peak)


def block(opt):
    import torch
    from indoor_matched_semantic import IndoorSemanticEngine
    name=ORDER[opt.block]
    require(not compute_pids() and digest(opt.weights)==STAGE1,"Need exclusive GPU and Stage1")
    p=protocol()
    require(p==read(OUT/"protocol.json"),"Unexpected source or environment")
    ring=name.endswith("12")
    if ring:
        model=create(name,opt.weights)
        s=model.engine
    else:
        s=IndoorSemanticEngine(opt.weights,"dense" if name.startswith("d18") else "i2",0)
    require(s.lora_sha256==LORA and not s.model.training and
            all(not x.requires_grad and (not x.is_floating_point() or x.dtype==torch.float32)
                for x in s.model.parameters()),"Frozen weights")
    cuda=torch.cuda
    cuda.synchronize()
    cuda.empty_cache()
    mine=compute_pids()
    require(len(mine)==1,"Concurrent GPU activity")
    records=[]
    for j,r in enumerate(p["reference"]["rows"]):
        k=r["key"]
        path=opt.images/(k+".png")
        require(digest(path)==r["rgb"] and compute_pids()==mine,"Timing or input drift")
        cuda.synchronize()
        cuda.reset_peak_memory_stats()
        t0=time.perf_counter()
        with torch.no_grad():
            if ring:
                with Image.open(path) as im:
                    x=np.asarray(im.convert("RGB"))
                y=segment(model,name,x)
                info={}
            else:
                y,info=conventional(s,name,path,torch)
        cuda.synchronize()
        ms=(time.perf_counter()-t0)*1000
        peak=max(cuda.max_memory_allocated(),info.get("forward_peak",0))
        require(compute_pids()==mine and sum(s.trace)==TOKENS[name] and s.audit["fallbacks"]==0,
                "Another GPU job or unexpected memory trace")
        require(y.dtype==np.uint8 and y.shape==(512,1024),"Output mismatch")
        records.append(dict(key=k,warm=j<2,allocated_peak=peak,ms=ms,trace=list(s.trace),
                            sha=sha256(y.tobytes()).hexdigest(),**info))
    save(OUT/f"block{opt.block}.json",dict(arm=name,protocol=digest(OUT/"protocol.json"),rows=records,
           gpu=cuda.get_device_name(),torch=str(torch.__version__),cuda=str(torch.version.cuda)))
    print(opt.block,name,round(np.mean([r["ms"] for r in records[2:]]),2),
          max(r["allocated_peak"] for r in records[2:])/MIB,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--block",type=int)
    opt=p.parse_args()
    if opt.block is not None:
        block(opt)
    else:
        if not OUT.exists():
            OUT.mkdir(parents=True)
            save(OUT/"protocol.json",protocol())
        require(read(OUT/"protocol.json")==protocol(),"Prior run protocol mismatch")
        for i in range(len(ORDER)):
            if not (OUT/f"block{i}.json").exists():
                subprocess.run([sys.executable,"-u","-B",__file__,"--images",str(opt.images),
                                "--weights",str(opt.weights),"--block",str(i)],check=True)
