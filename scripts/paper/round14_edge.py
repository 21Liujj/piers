"""Text-free, uncalibrated SPAN8 benchmark with an original indoor OmniSAM control."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from PIL import Image
from round13_indoor import Indoor,ROOT,STAGE1,LORA,require,save,read,digest,sources
from round13_timing import compute_pids

OUT=ROOT/"runs/round14/edge"
ORDER=["d18","s18","o12","o12","s18","d18"]
COUNTS={"d18":73728,"s18":4608,"o12":768}
FORWARDS={"d18":18,"s18":18,"o12":12}


def protocol():
    name="round13/timing/protocol.json"
    path=ROOT/"results"/name
    if not path.exists():
        path=ROOT/"runs"/name
    prev=read(path)
    require(prev["warm"]==2 and len(prev["rows"])==14,"Need paired 12-image timing set")
    return dict(code=digest(__file__),sources=sources(),reference=digest(path),rows=prev["rows"],
        order=ORDER,forwards=FORWARDS,tokens=COUNTS,checkpoint=STAGE1,lora=LORA,precision="fp32",
        text=False,calibrated=False,batch=1,warm=2,draws=10000,seed=1234,
        scope="Loaded FP32 model. RGB PNG read to CPU class IDs, batch one. "
              "No text, adapters beyond original frozen LoRA, or external detections. "
              "Original and sparse 18 use original predictor. 12 uses circular GPU fusion. "
              "CUDA synchronized. Separate process per block, forward then reverse order.")


def block(opt):
    import torch
    from indoor_matched_semantic import IndoorSemanticEngine
    p=protocol()
    name=ORDER[opt.block]
    require(not compute_pids() and digest(opt.weights)==STAGE1,"Exclusive GPU or checkpoint")
    if name=="o12":
        model=Indoor(opt.weights)
        engine=model.engine
    else:
        engine=IndoorSemanticEngine(opt.weights,"i2" if name=="s18" else "dense",0)
    require(engine.lora_sha256==LORA and not engine.model.training and
            all(not w.requires_grad and (not w.is_floating_point() or w.dtype==torch.float32)
                for w in engine.model.parameters()),"Frozen model")
    cuda=torch.cuda
    cuda.synchronize()
    cuda.empty_cache()
    own=compute_pids()
    require(len(own)==1,"Another GPU process")
    rows=[]
    for i,r in enumerate(p["rows"]):
        k=r["key"]
        f=opt.images/(k+".png")
        require(digest(f)==r["rgb"] and compute_pids()==own,"Changed image or competing worker")
        cuda.synchronize()
        cuda.reset_peak_memory_stats()
        st=time.perf_counter()
        if name=="o12":
            with Image.open(f) as im:
                pixels=np.asarray(im.convert("RGB"))
            y=model.predict(pixels,"c4_index")
        else:
            prob,y,info=engine.predict(f)
            del prob
        cuda.synchronize()
        ms=(time.perf_counter()-st)*1000
        peak=cuda.max_memory_allocated()/2**20
        reserved=cuda.max_memory_reserved()/2**20
        require(compute_pids()==own and y.shape==(512,1024) and y.dtype==np.uint8
                and sum(engine.trace)==COUNTS[name] and engine.audit["fallbacks"]==0,"Cost or output")
        require("piers_ljj.workers.entry" not in sys.modules and
                "piers_ljj.text.grounded_adapter" not in sys.modules,"I1 entered semantic run")
        if name!="o12":
            require(info["forward_calls"]==18,"Window count")
        rows.append(dict(key=k,ms=ms,warm=i<2,peak_mib=peak,reserved_mib=reserved,
            trace=list(engine.trace),sha=sha256(y.tobytes()).hexdigest()))
    save(OUT/f"block{opt.block}.json",dict(protocol=digest(OUT/"protocol.json"),arm=name,
        rows=rows,device=cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda))
    print(name,opt.block,np.mean([r["ms"] for r in rows[2:]]),flush=True)


def run(opt):
    p=protocol()
    if not OUT.exists():
        OUT.mkdir(parents=True)
        save(OUT/"protocol.json",p)
    require(read(OUT/"protocol.json")==p,"Protocol drift")
    for i in range(len(ORDER)):
        if not (OUT/f"block{i}.json").exists():
            subprocess.run([sys.executable,"-B","-u",__file__,"--block",str(i),
                            "--weights",str(opt.weights),"--images",str(opt.images)],check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--images",type=Path,required=True)
    parser.add_argument("--block",type=int,default=None)
    args=parser.parse_args()
    if args.block is None:
        run(args)
    else:
        block(args)
