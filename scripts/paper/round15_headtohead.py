"""Direct baseline vs local-buffer inference in four independent GPU processes."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from PIL import Image
from round13_indoor import ROOT, STAGE1, LORA, digest, read, require, save
from round14_edge import protocol as reference
from round13_timing import compute_pids
from round15_ring import create, segment

ORDER = ["d18", "paired12", "paired12", "d18"]
OUT = ROOT / "runs/round15/direct"
DATA = ROOT / "results/round15/direct"


def protocol():
    return dict(code=digest(__file__), ring=digest(Path(__file__).with_name("round15_ring.py")),
                reference=reference(), sequence=ORDER, units=["ms", "bytes", "bytes"],
                endpoint="Warm RGB PNG to CPU class IDs. No calibration or I1. Batch 1.")


def block(opt):
    import torch
    from indoor_matched_semantic import IndoorSemanticEngine
    name = ORDER[opt.block]
    p = protocol()
    require(p == read(OUT/"protocol.json") and not compute_pids() and digest(opt.weights)==STAGE1, "Inputs")
    if name == "d18":
        engine = IndoorSemanticEngine(opt.weights, "dense", 0)
        def infer(path):
            return engine.predict(path)[1]
    else:
        model = create(name, opt.weights)
        engine = model.engine
        def infer(path):
            with Image.open(path) as im:
                return segment(model, name, np.asarray(im.convert("RGB")))
    require(engine.lora_sha256 == LORA and not engine.model.training and
            all(not x.requires_grad and (not x.is_floating_point() or x.dtype==torch.float32)
                for x in engine.model.parameters()), "Unfrozen")
    cuda = torch.cuda
    cuda.synchronize()
    cuda.empty_cache()
    own = compute_pids()
    require(len(own)==1, "Shared device")
    rows = []
    for i, r in enumerate(p["reference"]["rows"]):
        path = opt.images/(r["key"]+".png")
        require(digest(path)==r["rgb"] and compute_pids()==own, "Image or device")
        cuda.synchronize()
        cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        y = infer(path)
        cuda.synchronize()
        elapsed = (time.perf_counter()-t0)*1000
        alloc, reserved = cuda.max_memory_allocated(), cuda.max_memory_reserved()
        require(compute_pids()==own and not engine.audit["fallbacks"] and
                y.shape==(512,1024) and y.dtype==np.uint8, "Output")
        rows.append(dict(key=r["key"], warm=i<2, sha=sha256(y.tobytes()).hexdigest(),
                         ms=elapsed, allocated=alloc, reserved=reserved, tokens=sum(engine.trace)))
    save(OUT/f"block{opt.block}.json", dict(protocol=digest(OUT/"protocol.json"), name=name,
          gpu=cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda, rows=rows))
    print(name, opt.block, np.mean([r["ms"] for r in rows[2:]]), flush=True)


def stats(folder):
    p = read(folder/"protocol.json")
    require(p == protocol(), "Protocol drift")
    base = folder.parents[1]
    expected = {"d18":read(base/"round14/original/frozen.json")["records"],
                "paired12":[r["paired12"] for r in read(base/"round15/ring/frozen.json")["records"]]}
    result, times = {}, {}
    for arm in ("d18","paired12"):
        refs = {r["key"]:r["sha"] for r in expected[arm]}
        blocks = []
        for i,a in enumerate(ORDER):
            if a!=arm:
                continue
            b = read(folder/f"block{i}.json")
            rows = b["rows"]
            require(b["protocol"]==digest(folder/"protocol.json") and b["name"]==a and
                    len(rows)==14 and b["gpu"]=="NVIDIA A800-SXM4-80GB", "Wrong block")
            for j,(r,x) in enumerate(zip(rows,p["reference"]["rows"])):
                require(r["key"]==x["key"] and r["warm"]==(j<2) and r["sha"]==refs[r["key"]]
                        and r["tokens"]==(73728 if a=="d18" else 768) and r["ms"]>0
                        and r["reserved"]>=r["allocated"]>0, "Mismatch in paired run")
            blocks.append(rows[2:])
        ms = np.array([[r["ms"] for r in rows] for rows in blocks])
        times[arm] = ms.mean(0)
        result[arm] = dict(mean=float(ms.mean()), p50=float(np.median(ms)), p95=float(np.percentile(ms,95)),
                           blocks=ms.mean(1).tolist(), allocated=max(r["allocated"] for r in sum(blocks,[]))/2**20,
                           reserved=max(r["reserved"] for r in sum(blocks,[]))/2**20)
    w = np.vstack([np.ones(12),np.random.default_rng(1234).multinomial(12,np.full(12,1/12),10000)])
    ratio = (w@times["d18"])/(w@times["paired12"])
    result["speedup"] = [float(ratio[0]),*np.quantile(ratio[1:],[.025,.975]).tolist()]
    print(result, flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("run","verify"))
    p.add_argument("--images",type=Path)
    p.add_argument("--weights",type=Path)
    p.add_argument("--block",type=int)
    opt = p.parse_args()
    if opt.mode=="verify":
        from round15_score import compare
        require(compare(stats(DATA),read(DATA/"metrics.json")), "Changed measurements")
    elif opt.block is not None:
        block(opt)
    else:
        OUT.mkdir(exist_ok=False,parents=True)
        save(OUT/"protocol.json",protocol())
        for j in range(4):
            subprocess.run([sys.executable,"-B","-u",__file__,"run","--images",str(opt.images),
                            "--weights",str(opt.weights),"--block",str(j)],check=True)
        save(OUT/"metrics.json",stats(OUT))
