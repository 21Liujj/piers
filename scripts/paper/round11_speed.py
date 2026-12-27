"""Stream latency on the same images as the accuracy study. CUDA batch=1, one process."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from round11_active import ROOT, manifest, digest, require, read
from round11_cost import idle, MIB
from round11_lite import Stream, architecture, count, save, DEFAULT_ARMS
from round10_ring_score import compare

OUT=ROOT/"runs/round11/speed"
CYCLIC=["ring10","orbit10","index10","index14"]
EXPORTS=["compact_bf10","q8_bf10","merge_bf10"]+CYCLIC
ARMS=DEFAULT_ARMS+["fold_fp18","fold_bf18","fold_bf10"]+EXPORTS
ORDER=ARMS+ARMS[::-1]
WARM=2
N=12


def sample(root):
    rows=manifest(root/"round10")
    parts=("syn","dense","replica")
    def rank(r):
        return sha256(("R11/latency/"+r["key"]).encode()).hexdigest()
    group=[sorted((r for r in rows if r["part"]==p),key=rank) for p in parts]
    return [g[N//3] for g in group[:WARM]]+[g[j] for j in range(N//3) for g in group]


def sources():
    return {k:digest(Path(__file__).with_name("round11_"+k+".py"))
            for k in ("speed","fold","lite","deploy","q8","merge","cyclic")}


def model_for(arm,root):
    if arm in CYCLIC:
        from round11_cyclic import Cyclic
        sha=read(root/"cyclic/protocol.json")["sha256"]
        return Cyclic(root/"lite_probe_bf/q8.pt",sha)
    if arm=="compact_bf10":
        from round11_deploy import PackedStream,load_cpu
        sha=read(root/"q8/frozen.json")["info"]["source_sha256"]
        return PackedStream(*load_cpu(root/"lite_probe_bf/compact.pt",sha,True))
    if arm=="q8_bf10":
        from round11_q8 import load
        sha=read(root/"q8/protocol.json")["sha256"]
        return load(root/"lite_probe_bf/q8.pt",sha)[0]
    if arm=="merge_bf10":
        from round11_merge import load
        return load(root/"merge/weights.pt",read(root/"merge/export.json")["sha256"])
    stream=Stream()
    if arm.startswith("fold_"):
        from round11_fold import fold_model
        fold_model(stream.model.eval())
    stream.set_precision(arm.split("_")[-1][:2])
    return stream


def benchmark(i):
    require(idle(),"A concurrent worker is using the GPU")
    spec=read(OUT/"protocol.json")
    arm=ORDER[i]
    tag=arm.split("_")[-1]
    n=int(tag[-2:]) if arm in CYCLIC else int(tag[2:])
    prefix=arm.split("_")[0]
    path=OUT.parent/("cyclic" if arm in CYCLIC else prefix if prefix in ("fold","q8","merge") else "lite")
    records={r["key"]:r["sha"] for r in read(path/"frozen.json")["records"]}
    runner=model_for(arm,OUT.parent)
    stream=runner.obj if arm in CYCLIC else runner
    cuda=stream.t.cuda
    cuda.empty_cache()
    data=[]
    for j,row in enumerate(spec["rows"]):
        rgb=Path(row["path"])
        file=path/(row["key"]+".npz")
        require(digest(rgb)==row["rgb"] and (arm in EXPORTS or stream.engine.checkpoint_sha256==row["checkpoint"])
                and digest(file)==records[row["key"]],"Input or reference changed")
        cuda.synchronize()
        cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        prediction=runner.run(rgb,arm if arm in CYCLIC else n)
        cuda.synchronize()
        elapsed=(time.perf_counter()-start)*1000
        with np.load(file) as f:
            require(np.array_equal(prediction,f[tag]),"Timed implementation differs from evaluation")
        if j>=WARM:
            data.append(dict(key=row["key"],wall_ms=elapsed,peak_alloc_mib=cuda.max_memory_allocated()/MIB,
                             peak_reserved_mib=cuda.max_memory_reserved()/MIB,
                             tokens=sum(v[0] for v in stream.vol),memory_bytes=sum(v[1] for v in stream.vol),
                             prediction=sha256(prediction.tobytes()).hexdigest()))
    record=dict(arm=arm,records=data,model=architecture(stream.model),gpu=cuda.get_device_name(),
                torch=str(stream.t.__version__),cuda=str(stream.t.version.cuda))
    save(OUT/f"block{i}.json",record)
    print(i,arm,"ms",np.mean([d["wall_ms"] for d in data]),"peak",
          max(d["peak_alloc_mib"] for d in data),flush=True)


def summarize(root):
    out=root/"round11/speed"
    p=read(out/"protocol.json")
    ids=[r["key"] for r in sample(root)[WARM:]]
    blocks=[read(out/f"block{i}.json") for i in range(len(ORDER))]
    require(p["rows"]==sample(root) and p["order"]==ORDER and p["sources"]==sources()
            and p["warm"]==WARM and p["batch"]==1 and p["seed"]==1234 and p["bootstrap"]==10000
            and p["reference"]=={k:digest(out.parent/k/"frozen.json") for k in ("lite","fold","q8","merge","cyclic")}
            and len(set(ids))==N and [b["arm"] for b in blocks]==ORDER
            and all([r["key"] for r in b["records"]]==ids for b in blocks)
            and all(len({b[k] for b in blocks})==1 for k in ("gpu","torch","cuda")),"Unpaired blocks")
    summary=dict(protocol=digest(out/"protocol.json"),gpu=blocks[0]["gpu"],torch=blocks[0]["torch"],
                 cuda=blocks[0]["cuda"],images=N,passes=2,arms={},speedup={},paired_ms={})
    data={}
    for a in ARMS:
        b,c=[b for b in blocks if b["arm"]==a]
        n=int(a[-2:]) if a in CYCLIC else int(a.split("_")[-1][2:])
        require(b["model"]==c["model"] and all(x["prediction"]==y["prediction"] and
                len(x["prediction"])==64 for x,y in zip(b["records"],c["records"])),"Repeat mismatch")
        rows=b["records"]+c["records"]
        require(all(r["tokens"]==count(n) and r["memory_bytes"]>0 and
                    0<r["peak_alloc_mib"]<=r["peak_reserved_mib"] and r["wall_ms"]>0 for r in rows)
                and len({r["memory_bytes"] for r in rows})==1,"Read budget or measurement")
        ms=np.asarray([d["wall_ms"] for d in rows])
        data[a]=ms.reshape(2,N).mean(0)
        summary["arms"][a]=dict(**b["model"],mean_ms=float(ms.mean()),p50_ms=float(np.median(ms)),
            p95_ms=float(np.percentile(ms,95)),block_ms=ms.reshape(2,N).mean(1).tolist(),
            peak_alloc_mib=max(r["peak_alloc_mib"] for r in rows),
            peak_reserved_mib=max(r["peak_reserved_mib"] for r in rows),fps=1000/float(ms.mean()),
            tokens=count(n),windows=n,memory_bytes=rows[0]["memory_bytes"])
    take=np.random.default_rng(1234).integers(N,size=(10000,N))
    avg={a:np.r_[x.mean(),x[take].mean(1)] for a,x in data.items()}
    def ci(v):
        return [float(v[0]),*np.quantile(v[1:],[.025,.975]).tolist()]
    for i in (0,1):
        packed,base=[[b["records"] for b in blocks if b["arm"]==k][i] for k in ("compact_bf10","bf10")]
        require(all(x["prediction"]==y["prediction"] for x,y in zip(packed,base)),"Compact mismatch")
    pairs=[(a,"fp18") for a in ARMS[1:]]+[(a,a[5:]) for a in ARMS if a.startswith("fold_")]
    pairs.extend([(a,"bf10") for a in EXPORTS]+[("merge_bf10","fold_bf10"),("q8_bf10","compact_bf10")])
    pairs.extend([("bf10","fp10"),("bf10","bf18"),("fold_bf10","fold_bf18")])
    pairs.extend([("index10","ring10"),("index10","orbit10"),("index10","q8_bf10"),("index10","index14")])
    for a,b in dict.fromkeys(pairs):
        summary["speedup"][a+"_vs_"+b]=ci(avg[b]/avg[a])
        summary["paired_ms"][a+"-"+b]=ci(avg[a]-avg[b])
    return summary


def run(resume):
    require(idle(),"Wait for exclusive GPU access")
    spec=dict(rows=sample(ROOT/"runs"),order=ORDER,sources=sources(),warm=WARM,batch=1,seed=1234,
         bootstrap=10000,reference={k:digest(OUT.parent/k/"frozen.json") for k in ("lite","fold","q8","merge","cyclic")},
         primary="bf10 vs fp18 on the same optimized stream. Compare elapsed time ratio of means.",
         scope="File read on warm cache, preprocessing, CUDA execution, fusion, CPU class map, sync. "
               "Model loading and GT excluded. No text branch. Peak allocated includes resident model. "
               "Memory bytes count only memory at attention input, not HBM traffic. "
               "Paired by image after averaging reversed blocks. Pointwise 95% intervals.")
    if resume:
        require(read(OUT/"protocol.json")==spec,"Cannot resume a changed experiment")
    else:
        OUT.mkdir(parents=True,exist_ok=False)
        save(OUT/"protocol.json",spec)
    for i in range(len(ORDER)):
        if resume and (OUT/f"block{i}.json").exists():
            continue
        subprocess.run([sys.executable,"-u",__file__,"block","--index",str(i)],check=True)
    save(OUT/"metrics.json",summarize(ROOT/"runs"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["run","resume","block","verify"])
    parser.add_argument("--index",type=int)
    args=parser.parse_args()
    if args.stage=="block":
        benchmark(args.index)
    elif args.stage=="verify":
        require(compare(summarize(ROOT/"results"),read(ROOT/"results/round11/speed/metrics.json")),
                "Summary changed")
        print("PASS paired stream timing, repeated predictions and attention input lengths")
    else:
        run(args.stage=="resume")
