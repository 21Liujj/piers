"""Match the dense-memory accuracy reference to the A800 device projection in the cost study."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import numpy as np
from PIL import Image
from round6_vision import ROOT, sha, save, SemanticEngine, ReadTrace
from round7_syn import read
from round7_allocation import iou

OUT = ROOT / "runs/round8/matched"
SYN = ROOT / "runs/round8/seam"
DENSE = ROOT / "runs/round6/vision"


def worker(rows):
    engine = SemanticEngine(ROOT, "dense", 0)
    trace = ReadTrace(engine, "dense")
    records = []
    for key, name, digest in rows:
        src = Path(name)
        if sha(src) != digest:
            raise ValueError("Input changed")
        trace.reset()
        p, _, report = engine.predict(src,project_on_device=True)
        if (report["forward_calls"] != 18 or report["ground_truth_reads"] or report["weights_updated"]
                or report["memory_audit"]["fallbacks"] or trace.lengths != [4096*i for i in range(1,9)]*2):
            raise ValueError("Not the dense path")
        file = OUT / (key + ".png")
        Image.fromarray(p.argmax(0).astype(np.uint8)).save(file)
        records.append(dict(key=key,input_sha=digest,checkpoint=report["checkpoint_sha256"],sha=sha(file)))
    return records


def predict(n):
    rows = [(r["image_id"],r["path"],r["input_sha256"]) for r in read(ROOT/"runs/round5/dense/inputs.json")]
    rows += [(r["image"],str(SYN/"images"/(r["image"]+".png")),r["rgb"])
             for r in read(SYN/"decisions.json")["records"]]
    if len(rows) != 180 or len({r[0] for r in rows}) != len(rows):
        raise ValueError("Input set changed")
    OUT.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=n) as pool:
        info = sum(pool.map(worker,[rows[i::n] for i in range(n)]),[])
    save(OUT / "frozen.json", dict(code=sha(Path(__file__)),records=info,workers=n))


def score(profile):
    from round6_joint_score import ground, label
    from round7_syn_score import scorer_index
    records = {r["key"]:r for r in read(OUT / "frozen.json")["records"]}
    dense = profile == "dense"
    if dense:
        truth = ground("dense")
        meta = {k:read(DENSE/"reuse"/(k+".json")) for k in truth}
    else:
        truth, mapping, _ = scorer_index(read(SYN / "protocol.json")["rows"])
        lut = np.full(256,255,np.uint8)
        lut[:23] = mapping
        meta = {r["image"]:r for r in read(SYN / "decisions.json")["records"]}
    values, delta = [], []
    for k,r in meta.items():
        a,b = OUT / (k+".png"), (DENSE/"reuse" if dense else SYN) / (k+".npz")
        s = records[k]
        if (sha(a)!=s["sha"] or sha(b)!=r.get("predictions_sha256",r.get("sha"))
                or s["input_sha"] != r.get("input_sha256",r.get("rgb"))
                or s["checkpoint"] != r.get("checkpoint_sha256",r.get("checkpoint"))):
            raise ValueError("Unpaired inference")
        before = np.asarray(Image.open(a))
        with np.load(b) as data:
            after = data["base"]
        if dense:
            gt = label("dense", truth[k])
            old = np.asarray(Image.open(ROOT/"runs/round6/original/original"/(k+".png")))
            delta.append(int((old != before).sum()))
        else:
            path = ROOT.parent/"data"/truth[k]["GT"]["path"]
            if sha(path)!=truth[k]["GT_sha256"]:
                raise ValueError("Label changed")
            gt = lut[np.asarray(Image.open(path))]
            idx = np.arange(1024)*400//1024
            before,after = before[idx],after[idx]
        valid = gt != 255
        values.append([np.bincount(13*gt[valid].astype(int)+x[valid],minlength=169) for x in [before,after]])
    n = len(values)
    h = np.array(values)
    w = np.vstack([np.ones(n),np.random.default_rng(1234).multinomial(n,np.full(n,1/n),10000)])
    a,b = (iou(w @ h[:,i]) for i in range(2))
    diff = b-a
    result = dict(images=n, dense=float(a[0]), reuse=float(b[0]),
        delta_pp=[float(diff[0]),*np.quantile(diff[1:],[.025,.975]).tolist()],
        projection_changed_pixels=sum(delta) if dense else None)
    np.savez_compressed(OUT / (profile+".npz"),ids=list(meta),hist=h)
    print(profile,result,flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step",choices=["predict","score"])
    p.add_argument("--workers",type=int,default=8)
    a = p.parse_args()
    if a.step=="predict":
        predict(a.workers)
    else:
        save(OUT/"metrics.json",{k:score(k) for k in ("dense","syn")})
