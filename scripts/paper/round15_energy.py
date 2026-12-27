"""A800 device energy per sustained single-image inference, measured by NVML."""
import argparse
import ctypes as ct
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from PIL import Image
from round13_indoor import ROOT,STAGE1,LORA,read,save,digest,require
from round13_timing import compute_pids
from round15_ablate import conventional,create,segment
from round14_edge import protocol as reference

OUT=ROOT/"runs/round15/energy"
ARMS=["d18","s18","dense12","o12","d18_both","paired12"]
ORDER=ARMS+ARMS[::-1]
CYCLES=2


class Counter:
    def __init__(self):
        self.lib=ct.CDLL("libnvidia-ml.so.1")
        self.handle=ct.c_void_p()
        n=ct.c_uint()
        self.check(self.lib.nvmlInit_v2())
        self.check(self.lib.nvmlDeviceGetCount_v2(ct.byref(n)))
        require(n.value==1,"Need one visible NVML device")
        self.check(self.lib.nvmlDeviceGetHandleByIndex_v2(0,ct.byref(self.handle)))

    def check(self,status):
        require(status==0,"NVML failure "+str(status))

    def read(self):
        value=ct.c_ulonglong()
        self.check(self.lib.nvmlDeviceGetTotalEnergyConsumption(self.handle,ct.byref(value)))
        return value.value

    def close(self):
        self.check(self.lib.nvmlShutdown())


def protocol():
    return dict(code=digest(__file__),ablate=digest(Path(__file__).with_name("round15_ablate.py")),
          ring=digest(Path(__file__).with_name("round15_ring.py")),cohort=reference(),cycles=CYCLES,
          order=ORDER,counter="nvmlDeviceGetTotalEnergyConsumption",unit="mJ",
          scope="Cumulative NVML device energy, batch 1, synchronized before and after each block. "
                "No idle correction. No text, external calibrator, loading or output files. "
                "Warm PNG decode, preprocessing, model, fusion and CPU labels. "
                "Other compute processes checked at block boundaries; not a system power meter.")


def block(opt):
    import torch
    from indoor_matched_semantic import IndoorSemanticEngine
    require(not compute_pids() and digest(opt.weights)==STAGE1,"Exclusive GPU and weights")
    name=ORDER[opt.block]
    p=protocol()
    require(read(OUT/"protocol.json")==p,"Protocol mismatch")
    if name.endswith("12"):
        model=create(name,opt.weights)
        s=model.engine
    else:
        s=IndoorSemanticEngine(opt.weights,"i2" if name=="s18" else "dense",0)
    require(s.lora_sha256==LORA and torch.cuda.device_count()==1,"Device mapping")
    cuda=torch.cuda
    cuda.synchronize()
    cuda.empty_cache()
    meter=Counter()
    rows=p["cohort"]["rows"]
    f=[opt.images/(r["key"]+".png") for r in rows]
    require(all(digest(path)==r["rgb"] for path,r in zip(f,rows)),"Changed images")

    def infer(path):
        if name=="d18_both":
            return conventional(s,name,path,torch)[0]
        if name.endswith("12"):
            with Image.open(path) as im:
                rgb=np.asarray(im.convert("RGB"))
            return segment(model,name,rgb)
        return s.predict(path)[1]

    with torch.no_grad():
        for path in f[:2]:
            infer(path)
        cuda.synchronize()
        mine=compute_pids()
        require(len(mine)==1,"Concurrent process")
        t0=time.perf_counter()
        lo=meter.read()
        labels=[infer(path) for path in f[2:]*CYCLES]
        cuda.synchronize()
        hi=meter.read()
        sec=time.perf_counter()-t0
        require(hi>lo and compute_pids()==mine,"Unusable energy block")
    meter.close()
    values=[sha256(y.tobytes()).hexdigest() for y in labels]
    save(OUT/f"block{opt.block}.json",dict(protocol=digest(OUT/"protocol.json"),
         name=name,start_mj=lo,stop_mj=hi,elapsed_s=sec,sha=values,device=cuda.get_device_name(),
         cuda=torch.version.cuda,torch=str(torch.__version__)))
    print(opt.block,name,"J/image",(hi-lo)/1000/len(labels),"seconds",sec,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--block",type=int)
    args=p.parse_args()
    if args.block is not None:
        block(args)
    else:
        if not OUT.exists():
            OUT.mkdir(parents=True)
            save(OUT/"protocol.json",protocol())
        require(read(OUT/"protocol.json")==protocol(),"Run changed")
        for i in range(len(ORDER)):
            if not (OUT/f"block{i}.json").exists():
                subprocess.run([sys.executable,"-u","-B",__file__,"--images",str(args.images),
                                "--weights",str(args.weights),"--block",str(i)],check=True)
