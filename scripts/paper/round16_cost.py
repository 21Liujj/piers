"""Exclusive A800 latency, peak and energy blocks. Uses the exact R16 outdoor paths."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from round16_visual import ROOT, ARMS, Outdoor, digest, manifest, read, require, save, spec, trace
from round13_timing import compute_pids
from round15_energy import Counter

OUT=ROOT/"runs/round16/cost"
ORDER=ARMS+ARMS[::-1]


def queue(rows):
    # Two unscored warm-up images. Six DensePASS, three SynPASS from each stratum.
    def draw(part,n):
        options=[r for r in rows if r["part"]==part]
        return sorted(options,key=lambda r:sha256(("cost16:"+r["key"]).encode()).digest())[:n]
    a,b,c=draw("dense",7),draw("syn",4),draw("replica",3)
    return [a[0],b[0]]+[x for group in zip(a[1:],b[1:]+c) for x in group]


def protocol(root):
    prior=root/"round16/visual"
    rows=manifest(root/"round10")
    require(read(prior/"protocol.json")==spec(rows),"Different visual run")
    return dict(code=digest(Path(__file__)),meter=digest(Path(__file__).with_name("round15_energy.py")),
                frozen=digest(prior/"frozen.json"), sequence=ORDER, warm=2,
                queue=[r["key"] for r in queue(rows)],
                measurement="Each block runs alone, loaded FP32 weights. Two warm-ups. "
                "Synchronized warm PNG through CPU class map per image, no I1, no output write. "
                "NVML meter brackets the twelve timed images including instrumentation. "
                "Device energy only, no idle subtraction.")


def measure(i):
    import torch
    a=ORDER[i]
    require(not compute_pids() and torch.cuda.device_count()==1,"Single free GPU required")
    p=protocol(ROOT/"runs")
    require(p==read(OUT/"protocol.json"),"Source change")
    rows=queue(manifest(ROOT/"runs/round10"))
    model=Outdoor(a)
    t=torch.cuda
    t.synchronize()
    t.empty_cache()
    own=compute_pids()
    require(len(own)==1,"Another compute job")
    for r in rows:
        require(digest(Path(r["path"]))==r["rgb"],"Input image drift")
    rec=[]
    meter=Counter()
    for j,r in enumerate(rows):
        path=Path(r["path"])
        t.synchronize()
        if j==2:
            require(compute_pids()==own,"GPU occupied")
            before=meter.read()
            start=time.perf_counter()
        t.reset_peak_memory_stats()
        tick=time.perf_counter()
        y=model.predict(path)
        t.synchronize()
        ms=1000*(time.perf_counter()-tick)
        rec.append(dict(key=r["key"],ms=ms,warm=j<2,allocated=t.max_memory_allocated(),
            reserved=t.max_memory_reserved(),tokens=sum(model.tokens),sha=sha256(y.tobytes()).hexdigest()))
    elapsed=time.perf_counter()-start
    after=meter.read()
    meter.close()
    require(compute_pids()==own and after>before,"Energy counter or shared device")
    refs={r["key"]:r["sha"][ARMS.index(a)] for r in read(OUT.parent/"visual/frozen.json")["records"]}
    require(all(r["sha"]==refs[r["key"]] for r in rec),"Parallel vs serial labels differ")
    save(OUT/f"block{i}.json",dict(arm=a,protocol=digest(OUT/"protocol.json"),rows=rec,
        device=t.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
        start_mj=before,stop_mj=after,elapsed_s=elapsed))
    print(i,a,float(np.mean([r["ms"] for r in rec[2:]])),(after-before)/12000,flush=True)


def run():
    p=protocol(ROOT/"runs")
    if not OUT.exists():
        OUT.mkdir(parents=True)
        save(OUT/"protocol.json",p)
    require(p==read(OUT/"protocol.json"),"Existing protocol differs")
    for i in range(len(ORDER)):
        if not (OUT/f"block{i}.json").exists():
            subprocess.run([sys.executable,"-B","-u",__file__,"--block",str(i)],check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--block",type=int)
    opt=p.parse_args()
    if opt.block is None:
        run()
    else:
        measure(opt.block)
