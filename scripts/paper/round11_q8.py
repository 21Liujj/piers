"""Storage-only per-output-channel int8. Restore BF16 weights before CUDA inference."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from round11_active import ROOT, digest, manifest, require
from round11_deploy import CONFIG, PackedStream, compact_decoder, file_sha, load_cpu
from round11_lite import architecture, count, save

OUT=ROOT/"runs/round11/q8"
SOURCES=["round11_q8.py","round11_deploy.py","round11_lite.py"]
FORMAT="piers-compact-channel-int8-v1"


def eligible(torch,model):
    return {name+".weight" for name,m in model.named_modules(remove_duplicate=False)
            if isinstance(m,(torch.nn.Linear,torch.nn.Conv2d)) and m.weight.numel()>=1024}


def export(weights,sha,path):
    torch,model=load_cpu(weights,sha,True)
    select=eligible(torch,model)
    seen,aliases,state,scales={},{},{},{}
    err=mass=0.
    for name,w in model.state_dict().items():
        key=(w.data_ptr(),w.dtype,tuple(w.shape),w.stride())
        if key in seen:
            aliases[name]=seen[key]
            require((name in select)==(seen[key] in select),"Ambiguous weight sharing")
            continue
        seen[key]=name
        if name not in select:
            state[name]=w
            continue
        x=w.float().flatten(1)
        scale=x.abs().amax(1)/127
        scale[scale==0]=1.
        q=(x/scale[:,None]).round().clamp_(-127,127).to(torch.int8)
        y=(q.float()*scale[:,None]).bfloat16().float()
        err+=float((y-x).square().sum())
        mass+=float(x.square().sum())
        scales[name]=scale
        state[name]=q.view_as(w)
    info=dict(source_sha256=sha,compact_bytes=weights.stat().st_size,
              architecture=architecture(model),quantized_tensors=len(scales),aliases=len(aliases),
              quantized_elements=sum(state[k].numel() for k in scales),
              scale_elements=sum(s.numel() for s in scales.values()),relative_l2=(err/mass)**.5)
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("xb") as f:
        torch.save(dict(format=FORMAT,state=state,aliases=aliases,scales=scales,info=info),f)
    print(json.dumps(dict(sha256=file_sha(path),file_bytes=path.stat().st_size,**info),allow_nan=False))


def load(weights,sha):
    require(file_sha(weights)==sha,"Expected trusted Q8 SHA-256")
    sys.path.insert(0,str(ROOT/"experiments/paper20261109/runtime"))
    import run_i3_semantic as runtime
    torch=runtime.torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    runtime.cv2.setNumThreads(0)
    runtime.v.setup_seed(1234)
    torch.backends.cudnn.benchmark=False
    sam=runtime.v.build_sam2(CONFIG,None,device=torch.device("cpu"))
    model=runtime.v.OmniSAM_adapt(sam,num_classes=13,num_maskmem=9)
    compact_decoder(torch,model)
    data=torch.load(weights,map_location="cpu",weights_only=True)
    require(data["format"]==FORMAT,"Wrong storage format")
    state,aliases,scales,info=(data[k] for k in ("state","aliases","scales","info"))
    require(not set(aliases)&set(state) and set(aliases.values())<=set(state)
            and set(scales)|{k for k,v in aliases.items() if v in scales}==eligible(torch,model),
            "Alias or quantization coverage mismatch")
    for name,s in scales.items():
        q=state[name]
        require(q.dtype==torch.int8 and s.dtype==torch.float32 and s.shape==(len(q),)
                and torch.isfinite(s).all() and (s>0).all(),"Invalid channel scale "+name)
        state[name]=(q.flatten(1).float()*s[:,None]).view_as(q).bfloat16()
    state.update({k:state[v] for k,v in aliases.items()})
    model.load_state_dict(state,strict=True,assign=True)
    require(architecture(model)==info["architecture"] and
            all(p.dtype==torch.bfloat16 for p in model.parameters()),"Restored BF16 shape or dtype")
    return PackedStream(torch,model.eval()),info


def worker(job):
    rows,weights,sha=job
    obj,info=load(weights,sha)
    records=[]
    for j,r in enumerate(rows):
        path,k=Path(r["path"]),r["key"]
        require(digest(path)==r["rgb"],k)
        pred=obj.run(path,10)
        dest=OUT/(k+".npz")
        with dest.open("xb") as f:
            np.savez_compressed(f,bf10=pred)
        records.append(dict(key=k,sha=digest(dest),calls=10,tokens=count(10)))
        if j%5==0:
            print("Q8",j+1,len(rows),k,flush=True)
    return info,records


def infer(weights,sha,n):
    rows=manifest(ROOT/"runs/round10")
    require(1<=n<=len(rows) and file_sha(weights)==sha,"Workers or Q8 digest")
    OUT.mkdir(exist_ok=False,parents=True)
    save(OUT/"protocol.json",dict(rows=rows,workers=n,seed=1234,bootstrap=10000,
         sha256=sha,file_bytes=weights.stat().st_size,format=FORMAT,windows=10,
         sources={k:digest(Path(__file__).with_name(k)) for k in SOURCES},
         primary="Q8-restored BF16 10-window minus ordinary BF16 10-window. "
                 "Pooled full mIoU, paired raw changes. Secondary FP32 18-window reference."))
    with ProcessPoolExecutor(max_workers=n) as pool:
        pieces=list(pool.map(worker,[(rows[j::n],weights,sha) for j in range(n)]))
    info=pieces[0][0]
    records=[r for _,block in pieces for r in block]
    require(all(i==info for i,_ in pieces) and len(records)==266
            and {r["key"] for r in records}=={r["key"] for r in rows},"Incomplete Q8 pass")
    save(OUT/"frozen.json",dict(protocol=digest(OUT/"protocol.json"),records=records,info=info))
    print("Frozen",len(records),info,flush=True)


def predict(weights,sha,image,output,verify):
    require(image and output.suffix.lower()==".png" and not output.exists(),"Image and unused PNG path")
    obj,_=load(weights,sha)
    pred=obj.run(image,10)
    if verify:
        with np.load(verify) as z:
            require(np.array_equal(pred,z["bf10"]),"Q8 reference differs")
    output.parent.mkdir(exist_ok=True,parents=True)
    with output.open("xb") as f:
        Image.fromarray(pred).save(f,format="PNG")
    print(json.dumps(dict(sha256=sha,png_sha256=file_sha(output),verified=bool(verify))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["export","predict","infer"])
    p.add_argument("--weights",type=Path,required=True,help="Compact BF16 for export, Q8 otherwise")
    p.add_argument("--sha256",type=str.lower,required=True)
    p.add_argument("--image",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--verify-npz",type=Path,help="Optional per-image Q8 NPZ")
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    require(a.stage=="infer" or a.output,"Specify a new --output")
    if a.stage=="export":
        export(a.weights,a.sha256,a.output)
    elif a.stage=="predict":
        predict(a.weights,a.sha256,a.image,a.output,a.verify_npz)
    else:
        infer(a.weights,a.sha256,a.workers)
