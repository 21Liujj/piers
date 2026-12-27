"""Score frozen R10 ring predictions, or replay the archived counts with NumPy only."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ARMS = ["line", "line_taper", "paired", "paired_taper", "ring", "ring_taper"]
REF = "r9_1024"
REGIONS = ["full", "seam128", "core32", "interior", "opposite128"]
N = {"syn": 80, "dense": 100}
PAIRS = [("ring_taper","line_taper"), ("ring","line"), ("ring_taper","line"),
         ("paired_taper","line_taper"), ("ring_taper","paired_taper"), ("line_taper","line"),
         ("paired","line"), ("ring","paired"), ("paired_taper","paired"), ("ring_taper","ring"),
         ("line",REF), ("ring_taper",REF)]


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    data = path.read_bytes()
    if path.suffix in (".json", ".py"):
        data = data.replace(b"\r\n", b"\n")
    return sha256(data).hexdigest()


def check(ok, where):
    if not ok:
        raise ValueError(where)


def manifest(out, refs):
    p, frozen = read(out/"protocol.json"), read(out/"frozen.json")
    prior = read(refs/"protocol.json")
    source = Path(__file__).with_name("round10_ring.py")
    check(frozen["protocol"] == sha(out/"protocol.json") and p["arms"] == ARMS
          and not p.get("pilot",False) and p["seed"] == 1234 and p["bootstrap"] == 10000
          and p["rows"] == prior["rows"] and p["primary"] and p["code"] == sha(source),
          "Ring protocol, inference code or cohort changed")
    records = {r["key"]:r for r in frozen["records"]}
    check(len(records) == len(frozen["records"]) == len(p["rows"]) == 180
          and set(records) == {r["key"] for r in p["rows"]}, "Invalid frozen keys")
    for k,r in records.items():
        check(re.fullmatch(r"[A-Za-z0-9_]+",k) and re.fullmatch("[0-9a-f]{64}",r["sha"])
              and r["calls"] == 54 and r["tokens"] == 27648, "Prediction budget mismatch " + k)
    return p,records


def reference(refs, part, rows):
    file = refs/(part+"_paired.npz")
    report = read(refs/"metrics.json")
    n = N[part]
    check(report["hist_order"] == ["dense","1024","indexed"] and sha(file) == report[part]["paired"],
          "Changed R9 archive")
    with np.load(file, allow_pickle=False) as z:
        ids, groups, hist = z["ids"], z["groups"], z["hist"]
    check(len(set(ids)) == len(set(groups)) == len(rows) == n and hist.shape == (n,3,169)
          and dict(zip(ids,groups)) == {r["key"]:r["group"] for r in rows}, "Unpaired R9 cohort")
    return ids,groups,hist[:,1],report[part]["paired"]


def histograms(gt, preds):
    # Disjoint bins: core, remainder of the seam, opposite meridian and rest.
    x = np.arange(2048)
    d = np.minimum(x,2047-x)
    band = np.where(d<32,0,np.where(d<128,1,np.where((x>=896)&(x<1152),2,3)))
    valid = gt != 255
    offset = (gt.astype(np.int32)*13 + 169*band.astype(np.int32))[valid]
    ix = np.arange(len(gt))*400//len(gt)
    result = []
    for pred in preds:
        check(pred.shape == (400,2048) and pred.dtype == np.uint8 and pred.max() < 13, "Bad class map")
        h = np.bincount(offset + pred[ix][valid], minlength=4*169).reshape(4,169)
        result.append([h.sum(0),h[0]+h[1],h[0],h[2]+h[3],h[2]])
    return np.asarray(result)


def collect(out, part, rows, ids, records):
    from round9_i2_rope_score import native_truth
    from round9_i2_rope import DENSE, SYN, rows_for
    check(rows == rows_for(part), "R9 data or checkpoint changed")
    by_key = {r["key"]:r for r in rows}
    labels = native_truth(part, rows)
    blocks, changed = [], []
    for k in ids:
        pred = out/(k+".npz")
        old = (SYN if part=="syn" else DENSE)/(k+".npz")
        check(sha(pred) == records[k]["sha"] and sha(old) == by_key[k]["sparse"],
              "Prediction hash mismatch " + k)
        with np.load(pred, allow_pickle=False) as z, np.load(old, allow_pickle=False) as ref:
            maps = [z[a] for a in ARMS] + [ref["base"]]
        gt = labels(k)
        check(gt.shape == (1024 if part=="syn" else 400,2048) and np.all((gt==255)|(gt<13)),
              "Unexpected native labels")
        blocks.append(histograms(gt,maps))
        changed.append(int(np.count_nonzero(maps[0] != maps[-1])))
    h = np.stack(blocks)
    return dict(hist=h[:,:-1],ref_hist=h[:,-1],line_changed_400x2048=np.asarray(changed))


def interval(v):
    return [float(v[0]), *np.quantile(v[1:],[.025,.975]).tolist()]


def summarize(z, part, reference_hist):
    n = N[part]
    h = z["hist"]
    prior = z["ref_hist"]
    changed = z["line_changed_400x2048"]
    check(h.shape == (n,len(ARMS),len(REGIONS),169) and prior.shape == (n,len(REGIONS),169)
          and h.dtype.kind in "iu" and prior.dtype.kind in "iu" and h.min() >= 0 and prior.min() >= 0
          and changed.shape == (n,) and changed.dtype.kind in "iu" and changed.min() >= 0
          and changed.max() <= 400*2048 and np.array_equal(prior[:,0],reference_hist),
          "Bad confusion dimensions or R9 replay mismatch")
    diff = np.any(h[:,0] != prior,axis=(1,2))
    check(not np.any(diff & (changed==0)), "Counts differ for identical class maps")
    h = np.concatenate([h,prior[:,None]],axis=1)
    check(np.array_equal(h[:,:,0],h[:,:,1]+h[:,:,3]) and np.all(h[:,:,2] <= h[:,:,1])
          and np.all(h[:,:,4] <= h[:,:,3]), "Inconsistent evaluation regions")
    check(np.all(h[:,:,1].sum(-1) <= (1024 if part=="syn" else 400)*256), "Seam area overflow")
    audit = dict(exact=not np.any(changed).item(), changed_images=int(np.count_nonzero(changed)),
                 changed_pixels=int(changed.sum()), changed_confusion_images=int(diff.sum()),
                 changed_ids=z["ids"][changed>0].tolist())
    if not audit["exact"]:
        print("WARNING",part,"line differs from R9 1024",audit,flush=True)
    result = dict(n=n,unit="route" if part=="syn" else "image",line_vs_r9=audit)
    rng = np.random.default_rng(1234)
    w = np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),10000)])
    main = {}
    for j,name in enumerate(REGIONS):
        cm = h[:,:,j].reshape(n,len(ARMS)+1,13,13)
        truth = cm.sum(3)
        check(np.all(truth == truth[:,:1]) and truth.sum() > 0, "Unpaired labels " + name)
        hits = np.diagonal(cm,axis1=2,axis2=3)
        union = truth + cm.sum(2) - hits
        pooled = (w @ np.stack([hits,union],axis=2).reshape(n,-1)).reshape(len(w),-1,2,13)
        values = 100*(pooled[:,:,0]/pooled[:,:,1].clip(1)).mean(2)
        vals = dict(zip(ARMS+[REF],values.T))
        deltas = {a+"-"+b:interval(vals[a]-vals[b]) for a,b in PAIRS}
        result[name] = dict(mIoU={a:float(v[0]) for a,v in vals.items()},delta_pp=deltas)
        main[name] = vals["ring_taper"] - vals["line_taper"]
    result["seam_minus_opposite_pp"] = interval(main["seam128"]-main["opposite128"])
    return result


def compare(new,old):
    if isinstance(new,dict):
        return new.keys() == old.keys() and all(compare(new[k],old[k]) for k in new)
    if isinstance(new,str) or (isinstance(new,list) and (not new or isinstance(new[0],str))):
        return new == old
    return np.shape(new) == np.shape(old) and np.allclose(new,old,rtol=0,atol=1e-9)


def run(out,refs,score):
    proto,records = manifest(out,refs)
    result = dict(code=sha(Path(__file__)), inference=sha(out/"frozen.json"), primary=proto["primary"],
                  arms=ARMS, control=REF, regions=REGIONS, seed=1234, bootstrap=10000,
                  pointwise="Pooled native 13-class mIoU. Absent union counts zero. Paired 95% in pp.",
                  physical_forwards=54*len(records),tokens_per_image=27648)
    blocks = {}
    for part in N:
        rows = [r for r in proto["rows"] if r["profile"]==part]
        ids,groups,baseline,digest = reference(refs,part,rows)
        file = out/(part+"_paired.npz")
        if score:
            z = dict(ids=ids,groups=groups,arms=ARMS,regions=REGIONS,**collect(out,part,rows,ids,records))
            blocks[part] = z
        else:
            with np.load(file,allow_pickle=False) as f:
                z = dict(f)
            for k,expected in (("ids",ids),("groups",groups),("arms",ARMS),("regions",REGIONS)):
                check(np.array_equal(z[k],expected),"Archive mismatch " + k)
        result[part] = summarize(z,part,baseline)
        result[part]["reference"] = digest
        for name in REGIONS:
            print(part,name,"ring_taper-line_taper",result[part][name]["delta_pp"]["ring_taper-line_taper"],
                  flush=True)
    for part in N:
        file = out/(part+"_paired.npz")
        if score:
            with file.open("xb") as f:
                np.savez_compressed(f,**blocks[part])
        result[part]["paired"] = sha(file)
    if score:
        with (out/"metrics.json").open("x") as f:
            json.dump(result,f,indent=2,allow_nan=False)
    else:
        check(compare(result,read(out/"metrics.json")), "Reported metrics differ from count replay")
        print("PASS R10 ring. Both cohorts, 5 regions and paired intervals verified.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["score","verify"])
    p.add_argument("--out",type=Path)
    p.add_argument("--references",type=Path)
    opts = p.parse_args()
    root = ROOT/("runs" if opts.stage=="score" else "results")
    run(opts.out or root/"round10/ring",opts.references or root/"round9/i2_rope",opts.stage=="score")
