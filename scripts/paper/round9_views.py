"""R9 paired views: 18 base steps and exactly one shared, centered ERP view."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

from round6_vision import SemanticEngine, Representatives, ROOT, sha, save, np
from round7_syn import canonical, read

OUT = ROOT / "runs/round9/views"
COLS = np.arange(-256,256) % 2048


def samples():
    old = read(ROOT/"runs/study-transfer/inputs.json")
    previous = read(ROOT/"runs/round7/syn/inputs.json")
    exclude = {r["pixels"] for r in old+previous}
    fit = {r["route"] for r in previous}
    test = {r["route"] for r in old}
    if fit & test or len(test)!=80 or len(fit)!=86:
        raise ValueError("Route overlap")
    index = read(ROOT/"configs/piers/paper20261109/datasets/synpass_samples.json")
    buckets = defaultdict(list)
    for r in index["samples"]:
        path = r["source"]["path"]
        route = path.split("/")[-2]
        if route not in fit|test or r["canonical_pixel_sha256"] in exclude:
            continue
        buckets[route].append(dict(source=path, pixels=r["canonical_pixel_sha256"],
            route=route,weather=path.split("/")[2],image_id=r["image_id"],
            source_sha256=r["source_sha256"],input_sha256=r["historical_canonical_png_sha256"],
            part="fit" if route in fit else "syn"))
    def hash_order(row):
        return hashlib.sha256(("PIERS/9/"+row["source"]).encode()).hexdigest()
    rows = [min(buckets[k],key=hash_order) for k in sorted(fit|test)]
    if len({r["pixels"] for r in rows}) != 166:
        raise ValueError("Nonunique frames")
    dense = read(ROOT/"runs/round5/dense/inputs.json")
    return sorted(rows,key=lambda r:r["part"]) + [dict(r,part="dense",route=r["image_id"]) for r in dense]


def worker(task):
    rows, out = task
    engine = SemanticEngine(ROOT,"i2",0,{"mode":"class_aware"})
    tracker = Representatives(engine)
    torch = engine.torch
    records = []
    for j, original in enumerate(rows):
        r = original if original["part"]=="dense" else canonical((original,out/"images"))
        key = r["image_id"]
        path = Path(r["path"])
        if sha(path)!=r["input_sha256"]:
            raise ValueError("Wrong RGB image")
        tracker.reset("reuse")
        file = out / (key+".npz")

        def probe(base,label,extras,observe,online,result):
            # Same physical window, opposite memory directions. Store both on the seam.
            if tracker.calls!=18:
                raise ValueError("Incomplete base")
            left = torch.cat([tracker.views[8][:,:,-256:],tracker.views[0][:,:,:256]],dim=2)
            right = torch.cat([tracker.views[9][:,:,-256:],tracker.views[17][:,:,:256]],dim=2)
            tv = (left-right).abs().sum(0).mul(.5).half().cpu().numpy()
            tracker.views.clear()
            patch = observe(0,1792)
            p,_,_ = engine.rt.fuse_cuda(base,label,[patch],engine.rt.base_coverage())
            b = online.astype(np.float16).argmax(0).astype(np.uint8)
            old = p.astype(np.float16).argmax(0).astype(np.uint8)
            if not np.array_equal(b[:,256:-256],old[:,256:-256]):
                raise ValueError("Changed outside view")
            with file.open("xb") as f:
                np.savez(f,base=b,old=old[:,COLS],p=online[:,:,COLS].astype(np.float16),
                         q=patch[1].astype(np.float16),tv=tv)
            return dict(extra_calls=1,mean_tv=float(tv.mean()))

        _,_,report = engine.predict(path,project_on_device=True,observation_probe=probe)
        trace = tracker.trace.summary(1024,1)
        if (report["ground_truth_reads"] or report["weights_updated"] or tracker.calls!=19
                or engine.audit["fallbacks"] or sum(trace["tokens"])!=10240):
            raise ValueError("Unexpected path")
        records.append(dict(key=key,raw=sha(file),rgb=sha(path),calls=tracker.calls,
                            tokens=trace["tokens"],ckpt=report["checkpoint_sha256"]))
        if j%10==0:
            print(key,j,len(rows),flush=True)
    return records


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--out",type=Path,default=OUT)
    args = p.parse_args()
    rows = samples()
    if len(rows)!=266 or len({r["image_id"] for r in rows})!=266:
        raise ValueError("Manifest mismatch")
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    (out/"images").mkdir()
    save(out/"protocol.json",dict(rows=rows,code=sha(Path(__file__)),workers=args.workers,
        center=1792,columns_each_side=[32,128],primary_band=128,physical_calls=19,
        planned="Frozen fusion per pixel. Compare legacy, average, centered crop only, cosine geometry, "
                "source-fitted convex blend. Full, seam, 32-column core and high pre-view TV half.",
        split="One SHA-ranked frame per location unseen in R7 and R8. The R4 pool has been used before."))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = sum(pool.map(worker,[(rows[i::args.workers],out) for i in range(args.workers)]),[])
    save(out/"complete.json",dict(records=records,protocol=sha(out/"protocol.json")))
