"""Paired single-GPU timings of the exact FP32 indoor evaluation paths."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from PIL import Image

from round10_ring_score import compare
from round13_indoor import (ARMS, ROOT, Indoor, STAGE1, LORA, cohort, cost, digest, read,
                            require, save, sources, subset, trace)

OUT=ROOT/"runs/round13/timing"
ORDER=ARMS+ARMS[::-1]
WARM=2
N=12
MIB=2**20


def compute_pids():
    lines=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid",
                                   "--format=csv,noheader,nounits"],text=True)
    return {int(s.strip()) for s in lines.splitlines() if s.strip()}


def spec(root):
    prior=root/"round13/indoor"
    p,lock=read(prior/"protocol.json"),read(prior/"frozen.json")
    rows=cohort(2)
    rec={r["key"]:r for r in lock["records"]}
    require(p["rows"]==rows and len(rec)==len(lock["records"])==len(rows)==134
            and set(rec)=={r["key"] for r in rows} and p["subset"]==subset(rows)
            and p["sources"]==sources() and p["arms"]==ARMS and p["checkpoint"]==STAGE1
            and p["lora"]==LORA and digest(prior/"protocol.json")==lock["protocol"],
            "Expected frozen 134-view SPAN8 experiment")
    chosen=[next(r for r in rows if r["key"]==key) for key in p["subset"]]
    groups={r["group"] for r in chosen}
    require(len(chosen)==len(groups)==N,"Need 12 distinct room-name groups")
    warm=[]
    for row in sorted(rows,key=lambda r:sha256(("R13/timing/"+r["key"]).encode()).digest()):
        if row["group"] not in groups:
            warm.append(row)
            groups.add(row["group"])
        if len(warm)==WARM:
            break
    sample=[dict(**r,reference=rec[r["key"]]["sha"]) for r in warm+chosen]
    return dict(code=digest(Path(__file__)),indoor=digest(prior/"frozen.json"),rows=sample,
                order=ORDER,warm=WARM,batch=1,seed=1234,bootstrap=10000,checkpoint=STAGE1,
                primary="FP32 c4_index vs legacy18, ratio of paired mean end-to-end times.",
                scope="CUDA synchronization around warm-cache PNG read, PIL RGB, preprocessing, "
                "inference, fusion, CPU hard labels and in-path audits. Excludes weight loading, "
                "external checks, process inspection, labels and text. legacy18 retains the original "
                "in-memory BMP bridge, CPU transfer of window logits, probability return, diagnostic "
                "timers, peak reset and zero-budget seam pass. A comparison of concrete software "
                "paths. No architectural-only speed claim. NVIDIA process list sampled outside timings. "
                "Two reversed blocks per policy. 24 timed observations, 12 paired units.")


def benchmark(i,weights,images):
    require(not compute_pids(),"Another CUDA process is present")
    p=read(OUT/"protocol.json")
    require(p==spec(ROOT/"runs") and 0<=i<len(ORDER),"Protocol changed")
    arm=ORDER[i]
    model=Indoor(weights)
    cuda=model.t.cuda
    cuda.synchronize()
    cuda.empty_cache()
    mine=compute_pids()
    # A container's host PID can differ from its process-namespace PID.
    require(len(mine)==1,"Expected one visible CUDA process after model loading")
    data=[]
    for j,row in enumerate(p["rows"]):
        k=row["key"]
        rgb=images/(k+".png")
        ref=OUT.parent/"indoor"/(k+".npz")
        require(digest(rgb)==row["rgb"] and digest(ref)==row["reference"],"Input changed "+k)
        require(compute_pids()==mine,"Concurrent CUDA worker before image")
        cuda.synchronize()
        cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        with Image.open(rgb) as image:
            pixels=np.asarray(image.convert("RGB"))
        pred=model.predict(pixels,arm)
        cuda.synchronize()
        ms=(time.perf_counter()-start)*1000
        alloc=cuda.max_memory_allocated()/MIB
        reserved=cuda.max_memory_reserved()/MIB
        require(compute_pids()==mine,"Concurrent CUDA worker after image")
        with np.load(ref,allow_pickle=False) as z:
            require(np.array_equal(pred,z[arm]),"Original FP32 class map changed "+k+" "+arm)
        data.append(dict(key=k,warm=j<WARM,wall_ms=ms,peak_alloc_mib=alloc,
                         peak_reserved_mib=reserved,tokens=list(model.engine.trace),
                         prediction=sha256(pred.tobytes()).hexdigest(),matched=True))
    block=dict(arm=arm,protocol=digest(OUT/"protocol.json"),records=data,gpu=cuda.get_device_name(),
               torch=str(model.t.__version__),cuda=str(model.t.version.cuda),
               exclusivity_checks=2*len(data)+2,single_visible_process=True)
    save(OUT/f"block{i}.json",block)
    print("block",i,arm,"mean ms",np.mean([r["wall_ms"] for r in data[WARM:]]),
          "peak MiB",max(r["peak_alloc_mib"] for r in data[WARM:]),flush=True)


def summarize(root):
    path=root/"round13/timing"
    p=read(path/"protocol.json")
    fingerprint=digest(path/"protocol.json")
    require(p==spec(root),"Timing protocol changed")
    files=[path/f"block{i}.json" for i in range(len(ORDER))]
    blocks=[read(f) for f in files]
    require([b["arm"] for b in blocks]==ORDER and
            all(len({b[name] for b in blocks})==1 for name in ("gpu","torch","cuda")),
            "Device or execution order mismatch")
    for b in blocks:
        require(b["protocol"]==fingerprint and b["single_visible_process"] and
                b["exclusivity_checks"]==2*(N+WARM)+2 and
                [r["key"] for r in b["records"]]==[r["key"] for r in p["rows"]],
                "Incomplete block")
        for i,r in enumerate(b["records"]):
            require(r["warm"]==(i<WARM) and r["tokens"]==trace(b["arm"]) and r["matched"]
                    and len(r["prediction"])==64 and 0<r["peak_alloc_mib"]<=r["peak_reserved_mib"]
                    and 0<r["wall_ms"]<float("inf"),"Bad measurement")
    result=dict(protocol=fingerprint,blocks=[digest(f) for f in files],gpu=blocks[0]["gpu"],
                torch=blocks[0]["torch"],cuda=blocks[0]["cuda"],images=N,passes=2,
                primary=p["primary"],scope=p["scope"],arms={},speedup={},paired_ms={})
    rng=np.random.default_rng(p["seed"])
    take=rng.integers(N,size=(p["bootstrap"],N))
    avg={}
    for a in ARMS:
        pair=[b["records"] for b in blocks if b["arm"]==a]
        require(all(x["prediction"]==y["prediction"] for x,y in zip(*pair)),"Repeat mismatch")
        timed=[r for block in pair for r in block[WARM:]]
        ms=np.array([r["wall_ms"] for r in timed]).reshape(2,N)
        by_image=ms.mean(0)
        avg[a]=np.r_[by_image.mean(),by_image[take].mean(1)]
        n,t=cost(a)
        result["arms"][a]=dict(windows=n,tokens=t,peak_tokens=max(trace(a)),
             mean_ms=float(ms.mean()),p50_ms=float(np.median(ms)),p95_ms=float(np.percentile(ms,95)),
             block_ms=ms.mean(1).tolist(),fps=1000/float(ms.mean()),
             peak_alloc_mib=max(r["peak_alloc_mib"] for r in timed),
             peak_reserved_mib=max(r["peak_reserved_mib"] for r in timed))
    def interval(x):
        return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
    pairs=[(a,"legacy18") for a in ARMS[1:]]+[("c4","c2"),("c4_index","c4"),
             ("c4_index","c2"),("c4_index","c2_index10")]
    for a,b in pairs:
        result["speedup"][a+"_vs_"+b]=interval(avg[b]/avg[a])
        result["paired_ms"][a+"-"+b]=interval(avg[a]-avg[b])
    return result


def run(args):
    require(not compute_pids(),"Wait for exclusive GPU access")
    require(digest(args.weights)==STAGE1,"Wrong SPAN8 checkpoint")
    p=spec(ROOT/"runs")
    require(all((args.images/(r["key"]+".png")).is_file() for r in p["rows"]),"Missing RGB")
    if args.stage=="resume":
        require(read(OUT/"protocol.json")==p,"Protocol changed")
    else:
        OUT.mkdir(exist_ok=False,parents=True)
        save(OUT/"protocol.json",p)
    for i in range(len(ORDER)):
        if args.stage=="resume" and (OUT/f"block{i}.json").exists():
            continue
        subprocess.run([sys.executable,"-u",__file__,"block","--index",str(i),
                        "--images",str(args.images),"--weights",str(args.weights)],check=True)
    report=summarize(ROOT/"runs")
    save(OUT/"metrics.json",report)
    print("Paired speedups",report["speedup"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["run","resume","block","verify"])
    parser.add_argument("--index",type=int)
    parser.add_argument("--weights",type=Path,default=ROOT/"runs/INDOOR-FOLD1-20261109/train/indoor_lora_last.pth")
    parser.add_argument("--images",type=Path,default=Path("/root/autodl-tmp/data_extra/Stanford2d3d_Seg/images"))
    opt=parser.parse_args()
    if opt.stage=="verify":
        result=summarize(ROOT/"results")
        require(compare(result,read(ROOT/"results/round13/timing/metrics.json")),"Statistics changed")
        print("PASS SPAN8 timing protocol, reversed blocks, prediction hashes and paired intervals")
    elif opt.stage=="block":
        benchmark(opt.index,opt.weights,opt.images)
    else:
        run(opt)
