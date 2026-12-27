"""Score frozen round-6 predictions only after all paired arms have completed.

All confidence intervals resample image IDs jointly across memory and observation
arms. Uniform denotes mIoU from the expected confusion under a single uniformly
random window. Random denotes one seeded realization shared by all memory arms.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT/"configs/piers/paper20261109"
DENSE = ROOT.parent/"piers-main/runs/DENSEPASS-PAIRED-COMPLETE-V3-20261109-r1"
POLICIES = ("reuse","medoid","outlier")
PLANS = ("center","adaptive","geometry","disagreement","joint")
STARTS = (1664,1728,1792,1856,1920)
SEED = 1234


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify(path,digest):
    if sha(path)!=digest:
        raise ValueError(f"Hash mismatch: {path}")


def validate(run):
    protocol = read(run/"protocol.json")
    done = read(run/"complete.json")
    verify(run/"protocol.json",done["protocol"])
    ids = protocol["ids"]
    if (not ids or len(ids)!=len(set(ids)) or len(ids)!=len(protocol["hashes"])
            or len(set(protocol["hashes"]))!=len(ids) or done["sequences"]!=3*len(ids)
            or tuple(protocol["policies"])!=POLICIES or tuple(protocol["starts"])!=STARTS
            or protocol["seam_each_side"]!=128):
        raise ValueError("Invalid cohort or incomplete factorial")
    costs = [128*i for i in range(1,9)]*2+[1024]*5
    audits,weights = {},set()
    for policy in POLICIES:
        for key,digest in zip(ids,protocol["hashes"]):
            folder = run/policy
            audit = read(folder/f"{key}.json")
            verify(folder/f"{key}.npz",audit["predictions_sha256"])
            p = audit["offline_probe"]
            if (audit["image_id"]!=key or audit["input_sha256"]!=digest or audit["policy"]!=policy
                    or audit["ground_truth_reads"]!=0 or audit["weights_updated"] is not False
                    or audit["all_memory_audit"]["fallbacks"] or audit["memory_audit"]["fallbacks"]
                    or audit["physical_forwards"]!=23 or audit["forward_calls"]!=18
                    or audit["per_one_view_forwards"]!=19 or audit["trace"]["tokens"]!=costs
                    or audit["unique_blocks"]!=17 or p["extra_calls"]!=5
                    or set(p["plans"])!=set(PLANS) or p["plans"]["center"]!=1792
                    or not set(p["plans"].values()).issubset(STARTS)):
                raise ValueError(f"Invalid audit: {policy}/{key}")
            for name in ("joint","geometry","disagreement"):
                ranks = p["scores"][name]
                order = sorted(range(5),key=lambda i:abs(STARTS[i]-1792))
                if (len(ranks)!=5 or not np.isfinite(ranks).all()
                        or STARTS[max(order,key=lambda i:ranks[i])]!=p["plans"][name]):
                    raise ValueError("Plan and frozen score disagree")
            weights.add(audit["checkpoint_sha256"])
            audits[policy,key] = audit
    if len(weights)!=1:
        raise ValueError("Unpaired model weights")
    return protocol,audits,weights.pop()


def index_rows(args,protocol):
    index = args.index or DENSE/"SCORER_ONLY_INDEX.json"
    if not args.index and not index.exists():
        index = CFG/"datasets/densepass_samples.json"
    raw = read(index)
    entries = raw["images"] if "images" in raw else raw["samples"]
    rows = {r["image_id"]:r for r in entries}
    if len(rows)!=len(entries) or not set(protocol["ids"]).issubset(rows):
        raise ValueError("Missing or ambiguous scorer labels")
    # Verify every pairing against the independent registered dataset if available.
    samples = CFG/"datasets/densepass_samples.json"
    if samples.exists():
        known = {r["image_id"]:r for r in read(samples)["samples"]}
        for key,digest in zip(protocol["ids"],protocol["hashes"]):
            ref = known[key]
            if (ref["GT_sha256"]!=rows[key]["GT_sha256"]
                    or digest not in (ref["historical_canonical_png_sha256"],ref["source_sha256"])):
                raise ValueError(f"Unregistered GT or image: {key}")
    mapping = read(CFG/"tasks.json")["densepass13"]["map"]
    if len(mapping)!=19 or mapping!=raw.get("map",mapping):
        raise ValueError("DensePASS taxonomy mismatch")
    lut = np.full(256,255,np.uint8)
    lut[:19] = mapping
    return rows,lut,sha(index)


def load_gt(row,lut,root):
    targets = [Path(row["GT_path"])] if "GT_path" in row else []
    if root:
        if targets:
            targets.insert(0,root/targets[0].name)
        else:
            targets = [root/row["GT"]["path"],root/Path(row["GT"]["path"]).name]
    elif not targets:
        targets = [d/row["GT"]["path"] for d in (ROOT.parent/"data",ROOT/"data")]
    path = next((p for p in targets if p.is_file()),None)
    if path is None:
        raise FileNotFoundError(f"Cannot locate {row['image_id']} GT under {targets}")
    verify(path,row["GT_sha256"])
    with Image.open(path) as im:
        raw = np.array(im)
    if raw.shape!=(400,2048) or not np.isin(raw,[*range(19),255]).all():
        raise ValueError("Unexpected DensePASS labels")
    return lut[raw]


def collect(run,protocol,audits,labels,lut,gt_root):
    data = {region:defaultdict(list) for region in ("full","seam")}
    fixed = np.random.default_rng(SEED).choice(STARTS,size=len(protocol["ids"]))
    for i,key in enumerate(protocol["ids"]):
        gt = load_gt(labels[key],lut,gt_root)
        # One pass gives separate confusion matrices for the seam and interior.
        ok = gt!=255
        cols = np.arange(2048)
        interior = (cols>=128)&(cols<1920)
        offset = (13*gt.astype(np.int32)+169*interior)[ok]
        for policy in POLICIES:
            plans = dict(audits[policy,key]["offline_probe"]["plans"],random=int(fixed[i]))
            with np.load(run/policy/f"{key}.npz",allow_pickle=False) as z:
                if set(z.files)!={"base",*map(str,STARTS)}:
                    raise ValueError("Incomplete candidate views")
                base = z["base"]
                conf = {}
                for arm in ("base",*STARTS):
                    a = base if arm=="base" else z[str(arm)]
                    if a.shape!=gt.shape or a.dtype!=np.uint8 or a.max()>=13:
                        raise ValueError("Invalid semantic map")
                    if arm!="base":
                        outside = (cols-arm)%2048>=512
                        if not np.array_equal(a[:,outside],base[:,outside]):
                            raise ValueError("Prediction changed outside its selected view")
                    conf[arm] = np.bincount(offset+a[ok],minlength=338).reshape(2,13,13)
            hists = {"base":conf["base"],**{k:conf[v] for k,v in plans.items()}}
            hists["uniform"] = np.mean([conf[x] for x in STARTS],axis=0)
            hists.update({f"fixed{x}":conf[x] for x in STARTS if x!=1792})
            for name,h in hists.items():
                data["full"][policy+"/"+name].append(h.sum(0))
                data["seam"][policy+"/"+name].append(h[0])
        if (i+1)%20==0:
            print("scored",i+1,len(protocol["ids"]),flush=True)
    return data


def interval(x):
    return np.quantile(x,[.025,.975]).tolist()


def iou(h):
    t = np.diagonal(h,axis1=-2,axis2=-1)
    u = h.sum(-1)+h.sum(-2)-t
    return np.divide(100.*t,u,out=np.zeros_like(t,dtype=float),where=u>0)


def summary(table,w):
    arms,boots,loo = {},{},{}
    for name,hs in table.items():
        h = np.asarray(hs,dtype=float)
        total = h.sum(0)
        scores = iou(total)
        # The 13 diagonals and row/column totals suffice for every replicate.
        t = np.diagonal(h,axis1=1,axis2=2)
        u = h.sum(1)+h.sum(2)-t
        bt,bu = w@t,w@u
        boots[name] = np.divide(100*bt,bu,out=np.zeros_like(bt),where=bu>0).mean(1)
        loo[name] = iou(total-h).mean(1)
        arms[name] = dict(miou=float(scores.mean()),iou=scores.tolist(),
                          pixel_accuracy=float(100*np.trace(total)/total.sum()),
                          paired_sample95=interval(boots[name]))
    def diff(a,b,c=None,d=None):
        terms = [(1,a),(-1,b)] if c is None else [(1,a),(-1,b),(-1,c),(1,d)]
        delta = sum(s*arms[k]["miou"] for s,k in terms)
        boot = sum(s*boots[k] for s,k in terms)
        jack = sum(s*loo[k] for s,k in terms)
        return dict(delta_pp=float(delta),paired95=interval(boot),
                    loo_range_pp=[float(jack.min()),float(jack.max())] if len(w[0])>1 else None)
    memory,obs,interaction = {},{},{}
    for policy in POLICIES:
        for ref in ("base","center","uniform","random","adaptive","geometry","disagreement"):
            obs[f"{policy}:joint-{ref}"] = diff(policy+"/joint",policy+"/"+ref)
        obs[f"{policy}:center-base"] = diff(policy+"/center",policy+"/base")
    for a,b in (("medoid","reuse"),("outlier","reuse"),("medoid","outlier")):
        for strategy in ("base","center","joint","uniform","adaptive"):
            memory[f"{a}-{b}:{strategy}"] = diff(a+"/"+strategy,b+"/"+strategy)
        for ref in ("base","center","uniform","adaptive"):
            interaction[f"{a}-{b}:joint-{ref}"] = diff(a+"/joint",a+"/"+ref,b+"/joint",b+"/"+ref)
    return dict(arms=arms,memory=memory,observation=obs,interaction=interaction,
                combined=diff("medoid/joint","reuse/center"))


def mechanisms(ids,audits,w):
    measurements,decisions = {},{}
    for policy in POLICIES:
        items = [audits[policy,key] for key in ids]
        plans = [r["offline_probe"]["plans"] for r in items]
        decisions[policy] = dict(
            selected={k:dict(Counter(p[k] for p in plans)) for k in PLANS},
            joint_different={k:sum(p[k]!=p["joint"] for p in plans) for k in PLANS})
        measurements[policy] = dict(
            distortion=np.array([a["distortion"] for a in items]),
            duplicate_pct=np.array([a["trace"]["duplicate_cells"]*100./9216 for a in items]),
            mean_tv=np.array([a["offline_probe"]["mean_tv"] for a in items]))
    result = {}
    for metric in measurements["reuse"]:
        values = {k:measurements[k][metric] for k in POLICIES}
        report = dict(means={k:float(v.mean()) for k,v in values.items()})
        for a,b in (("medoid","reuse"),("outlier","reuse"),("medoid","outlier")):
            d = values[a]-values[b]
            report[f"{a}-{b}"] = dict(delta=float(d.mean()),paired95=interval(w@d/len(d)))
        result[metric] = report
    return dict(metrics=result,decisions=decisions)


def main(args):
    run = args.run.resolve()
    dest = args.out or run/"score"
    if dest.exists():
        raise FileExistsError(dest)
    protocol,audits,ckpt = validate(run)
    labels,lut,index = index_rows(args,protocol)
    data = collect(run,protocol,audits,labels,lut,args.gt_root)
    n = len(protocol["ids"])
    w = np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),10000).astype(float)
    report = dict(images=n,code=sha(Path(__file__)),protocol=sha(run/"protocol.json"),
                  index=index,checkpoint=ckpt,seed=SEED,bootstrap=len(w),
                  inference=protocol["code"],physical_forwards=23*n*3,
                  single_view_forwards=19,base_forwards=18,primary=protocol["primary"],
                  uniform=protocol["uniform"],seam_each_side=128,
                  uncertainty="Paired image bootstrap, pointwise percentile intervals, fixed 13-class macro denominator",
                  mechanisms=mechanisms(protocol["ids"],audits,w))
    for region,h in data.items():
        report[region] = summary(h,w)
        print(region,report[region]["memory"]["medoid-reuse:base"],
              report[region]["observation"]["medoid:joint-center"],
              report[region]["interaction"]["medoid-reuse:joint-center"],flush=True)
    dest.mkdir(parents=True,exist_ok=False)
    for region,h in data.items():
        np.savez_compressed(dest/f"{region}.npz",ids=protocol["ids"],**h)
    with (dest/"metrics.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--index",type=Path)
    p.add_argument("--gt-root",type=Path,help="Relocated GT folder, or data root for densepass_samples.json")
    main(p.parse_args())
