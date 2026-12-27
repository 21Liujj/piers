"""Direction-specific ablation for mutually exclusive class prompts, fixed semantics.

No editing of the semantic output, no extra text prompts and no re-entry into I1.
GT is only opened after masks for every image have been frozen.
"""
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
from round6_joint import ROOT, read, save, sha
from round6_joint_score import ground, label

OUT = ROOT / "runs/round8/masks"
ARMS = ("prior", "base", "accepted", "consistency", "random", "intersection")


def revise(mask, base, limited, seed):
    """Remove only contradictory positives. A tied or unsupported decision may abstain."""
    rng = np.random.default_rng(seed)
    count = mask.sum(0)
    multi = count > 1
    y,x = np.where(multi)
    proposals = mask[:,y,x]
    frozen = base[y,x]
    chosen = limited[y,x]
    cls = np.arange(11)[:,None]
    initial = (cls == frozen) & proposals
    adopted = (cls == chosen) & proposals
    support = initial.any(0)
    edited = (chosen != frozen) & adopted.any(0)
    # Preserve a semantic adoption when it is already represented in the current masks.
    use = support | edited
    keep = np.where(edited[None], adopted, initial)
    # The matched deletion arm keeps one uniformly random existing class on the same pixels.
    random_id = np.where(proposals, rng.random(proposals.shape), -1).argmax(0)
    variants = {"prior":mask}
    for name, apply, value in (("base", support, initial), ("accepted",edited,adopted),
                               ("consistency",use,keep), ("random",use,cls==random_id)):
        a = mask.copy()
        a[:,y[apply],x[apply]] = value[:,apply]
        if np.any(a & ~mask) or np.any(a.any(0) != mask.any(0)):
            raise ValueError("Support changed")
        variants[name] = a
    if not np.array_equal(variants["consistency"].sum(0), variants["random"].sum(0)):
        raise ValueError("Deletion control mismatch")
    variants["intersection"] = mask & (limited[None] == cls[:,:,None])
    return variants, [int(multi.sum()),int(edited.sum()),int(use.sum()),
                      int(mask.sum() - variants["consistency"].sum())]


def predict(job):
    profile, key, seed = job
    src = ROOT / "runs/round3" / profile / (key + ".npz")
    digest = sha(src)
    if digest != read(src.with_suffix(".json"))["output_sha256"]:
        raise ValueError("Changed R3 masks")
    with np.load(src) as f:
        mask = np.unpackbits(f["bounded"],axis=2,count=2048).astype(bool)
        v, totals = revise(mask,f["base"],f["limited"],seed)
    dst = OUT / profile / src.name
    with dst.open("xb") as file:
        np.savez_compressed(file, **{k:np.packbits(a,axis=2) for k,a in v.items()})
    return dict(key=key, seed=seed, counts=totals, sha=sha(dst), source=digest)


def assess(job):
    profile, record, meta = job
    dst = OUT / profile / (record["key"] + ".npz")
    if sha(dst) != record["sha"]:
        raise ValueError("Prediction changed")
    gt = label(profile,meta)
    valid = gt != 255
    positive = np.bincount(gt[gt<11],minlength=11)
    iy,ix = np.where(gt<11)
    z = []
    with np.load(dst) as f:
        for name in ARMS:
            p = np.unpackbits(f[name],axis=2,count=2048).astype(bool)
            p &= valid[None]
            tp = np.bincount(gt[iy,ix],weights=p[gt[iy,ix],iy,ix],minlength=11)
            pred = p.sum((1,2))
            z.append(np.stack([tp, pred-tp, positive-tp]))
    return np.stack(z)


def evaluate(profile, pool):
    dst = OUT / profile
    frozen = read(dst / "frozen.json")
    truth = ground(profile)
    ids = [r["key"] for r in frozen]
    if set(ids) != truth.keys() or len(ids)!=100:
        raise ValueError("DensePASS protocol mismatch")
    arr = np.stack(list(pool.map(assess, [(profile,r,truth[r["key"]]) for r in frozen])))
    w = np.vstack([np.ones(100),np.random.default_rng(1234).multinomial(100,np.full(100,.01),10000)])
    dist = {}
    for j,name in enumerate(ARMS):
        h = (w @ arr[:,j].reshape(100,-1)).reshape(-1,3,11)
        tp,fp,fn = h.transpose(1,0,2)
        dist[name] = dict(mask11=100*(tp/np.maximum(tp+fp+fn,1)).mean(1),
                          precision=100*tp.sum(1)/np.maximum((tp+fp).sum(1),1),
                          recall=100*tp.sum(1)/np.maximum((tp+fn).sum(1),1),
                          fp=fp.sum(1), fn=fn.sum(1))
    summary = {m:{k:float(v[0]) for k,v in z.items()} for m,z in dist.items()}
    comparisons = {}
    for m in ARMS:
        a = {}
        for k,v in dist[m].items():
            d = dist["consistency"][k] - v
            a[k] = [float(d[0]), *np.quantile(d[1:],[.025,.975]).tolist()]
        comparisons["consistency-"+m] = a
    counts = np.asarray([r["counts"] for r in frozen])
    np.savez_compressed(dst / "per_image.npz",ids=ids,arms=ARMS,tp_fp_fn=arr,counts=counts)
    save(dst / "metrics.json", dict(arms=summary, contrasts=comparisons,
         totals=dict(zip(["multi","edited","resolved","removed"],counts.sum(0).tolist())),
         metric="11 fixed class masks, macro IoU from pooled counts. Micro precision/recall, 10000 paired image resamples.",
         code=sha(__import__("pathlib").Path(__file__))))
    print(profile,summary["prior"],comparisons["consistency-prior"],flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=["predict","score"])
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=5) as pool:
        for profile in ["dense","sparse"]:
            if args.stage == "predict":
                (OUT / profile).mkdir(parents=True,exist_ok=False)
                ids = read(ROOT / "runs/round3/protocol.json")["ids"]
                jobs = [(profile,key,1234+i) for i,key in enumerate(ids)]
                save(OUT / profile / "frozen.json", list(pool.map(predict,jobs)))
            else:
                evaluate(profile,pool)
