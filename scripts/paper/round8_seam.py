"""Fixed half-budget replication on the other 80 historical SynPASS routes.

One view per image is physically collected to allow exact matched replay.
Only base-view scores inform the allocation. No tuning or label-dependent selection.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from round6_vision import SemanticEngine, Representatives, choose, ROOT, save, sha
from round7_syn import canonical, read
from round7_allocation import iou

OUT = ROOT / "runs/round8/seam"


def worker(rows):
    engine = SemanticEngine(ROOT, "i2", 0, {"mode":"class_aware"})
    sampler = Representatives(engine)
    records = []
    for item in rows:
        r = canonical((item, OUT / "images"))
        sampler.reset("reuse")
        key = r["image_id"]
        path = OUT / (key + ".npz")

        def probe(base,label,extras,observe,online,result):
            tv = sampler.disagreement()
            coverage = engine.rt.base_coverage()
            _, values = choose(engine.rt, base, coverage, tv)
            cols = np.arange(-128,128) % 2048
            probs = base[:,:,cols].astype(np.float32)
            probs /= probs.sum(0).clip(1e-8)
            entropy = -(probs * np.log(probs.clip(1e-8))).sum(0).mean()
            risk = engine.rt.risk_cuda(base)[:,cols].mean()
            signals = dict(tv=float(values["joint"][2]), entropy=float(entropy), risk=float(risk),
                           unweighted=float(tv[cols].mean()), global_tv=float(tv.mean()))
            patch = observe(0, 1792)
            p,_,_ = engine.rt.fuse_cuda(base,label,[patch],coverage)
            pred = online.astype(np.float16).argmax(0).astype(np.uint8)
            center = p.astype(np.float16).argmax(0).astype(np.uint8)
            if not np.array_equal(pred[:,256:-256], center[:,256:-256]):
                raise ValueError("Outside-view modification")
            with path.open("xb") as f:
                np.savez_compressed(f, base=pred, center=center)
            return signals

        _,_,audit = engine.predict(r["path"], observation_probe=probe, project_on_device=True)
        trace = sampler.trace.summary(1024, 1)
        if (audit["forward_calls"] != 18 or sampler.calls != 19 or engine.audit["fallbacks"]
                or audit["weights_updated"] or audit["ground_truth_reads"] or sum(trace["tokens"]) != 10240):
            raise ValueError("Budget mismatch")
        records.append(dict(image=key, route=r["route"], signals=audit["offline_probe"], sha=sha(path),
                            rgb=r["input_sha256"], checkpoint=audit["checkpoint_sha256"]))
    return records


def infer(workers):
    rows = read(ROOT / "runs/study-transfer/inputs.json")
    previous = read(ROOT / "runs/round7/syn/inputs.json")
    if len(rows) != 80 or len(previous) != 172:
        raise ValueError("Unexpected route counts")
    for field in ["route","image_id","pixels"]:
        current = {r[field] for r in rows}
        if len(current) != 80 or current & {r[field] for r in previous}:
            raise ValueError("Overlap with round 7")
    OUT.mkdir(parents=True,exist_ok=False)
    (OUT / "images").mkdir()
    save(OUT / "protocol.json", dict(code=sha(Path(__file__)), rows=rows, budget=40,
        physical=19*80, replay=18*80+40, workers=workers,
        primary="seam mIoU TV vs uniform expected confusion at 40/80, 128 columns per side",
        secondary="TV vs entropy and project risk. Historical routes, not a new blind holdout."))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = sum(pool.map(worker,[rows[i::workers] for i in range(workers)]), [])
    records.sort(key=lambda r:r["image"])
    if len({r["image"] for r in records}) != 80:
        raise ValueError("Incomplete")
    order = {s:np.argsort([-r["signals"][s] for r in records],kind="stable")[:40].tolist()
             for s in records[0]["signals"]}
    save(OUT / "decisions.json", dict(records=records, indices=order, protocol=sha(OUT / "protocol.json")))
    print("80 routes frozen", flush=True)


def score():
    from round7_syn_score import scorer_index
    spec = read(OUT / "protocol.json")
    d = read(OUT / "decisions.json")
    if d["protocol"] != sha(OUT / "protocol.json"):
        raise ValueError("Changed protocol")
    idx, mapping, _ = scorer_index(spec["rows"])
    lut = np.full(256,255,np.uint8)
    lut[:23] = mapping
    hist = {"seam":[], "full":[]}
    for row in d["records"]:
        pred = OUT / (row["image"] + ".npz")
        item = idx[row["image"]]
        file = ROOT.parent / "data" / item["GT"]["path"]
        if sha(file) != item["GT_sha256"] or sha(pred) != row["sha"]:
            raise ValueError("Pair mismatch")
        y = lut[np.asarray(Image.open(file))]
        valid = y != 255
        seam = valid.copy()
        seam[:,128:-128] = False
        with np.load(pred) as f:
            p = [f[k][np.arange(1024)*400//1024] for k in ["base","center"]]
            for region, mask in (("full",valid), ("seam",seam)):
                hist[region].append([np.bincount(y[mask].astype(int)*13 + a[mask], minlength=169)
                                     for a in p])
    rng = np.random.default_rng(1234)
    w = np.vstack([np.ones(80),rng.multinomial(80,np.full(80,1/80),10000)])
    rand = rng.random((5000,80)).argsort(1).argsort(1) < 40
    scores = {}
    for region,data in hist.items():
        h = np.asarray(data)
        inc = h[:,1] - h[:,0]
        base = w @ h[:,0]
        outcomes = dict(uniform=iou(base + .5*(w @ inc)), all=iou(base+w@inc), base=iou(base))
        for k, ix in d["indices"].items():
            if len(set(ix)) != 40:
                raise ValueError("Bad budget")
            outcomes[k] = iou(base + w[:,ix] @ inc[ix])
        diffs = {}
        for name,arr in outcomes.items():
            delta = outcomes["tv"] - arr
            diffs["tv-"+name] = [float(delta[0]),*np.quantile(delta[1:],[.025,.975]).tolist()]
        trials = iou(base[:1]+rand.astype(float)@inc)
        scores[region] = dict(mIoU={k:float(v[0]) for k,v in outcomes.items()}, contrasts=diffs,
            random_ge_rate=float((1+(trials>=outcomes["tv"][0]).sum())/5001),
            random95=np.quantile(trials,[.025,.975]).tolist())
        print(region, scores[region], flush=True)
    np.savez_compressed(OUT / "paired.npz", ids=[r["image"] for r in d["records"]], **hist)
    save(OUT / "metrics.json",scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=["infer","score"])
    p.add_argument("--workers",type=int,default=8)
    args = p.parse_args()
    if args.stage == "infer":
        infer(args.workers)
    else:
        score()
