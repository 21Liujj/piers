"""Native 13-class quality vs R10. Archives replay with NumPy only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re

from round9_verify import arrays, interval, np, replay, weights, valid_hash
from round10_ring_score import histograms, compare
from round11_active import ROOT, REGIONS, digest, manifest, read, require
from round11_active_score import labels, PARTS, RARE

REFS=["line","ring_taper"]
FLOOR=-1.


def decode(name):
    m=re.fullmatch(r"([a-z][a-z_]*)([1-9][0-9]*)",name)
    require(m is not None,"Bad policy name "+name)
    n=int(m[2])
    require(n>=2 and n%2==0,"Two equally sized sweeps required")
    return m[1],n


def costs(n):
    f=n//2
    return dict(forwards=n,tokens=128*f*(f-1),peak=128*(f-1),
                forward_reduction_pct=100*(1-n/18),token_reduction_pct=100*(1-f*(f-1)/72))


def pairs(names):
    # Include equal-cost, equal-precision and original-baseline comparisons.
    result=[(a,b) for a in names for b in REFS]
    for a in names:
        tag,n=decode(a)
        for b in names:
            other,m=decode(b)
            if (n==m and tag!="fp" and other=="fp") or (tag==other and n<m):
                result.append((a,b))
    result.append(("ring_taper","line"))
    return result


def audit(root):
    out=root/"round11/lite"
    p=read(out/"protocol.json")
    lock=read(out/"frozen.json")
    require(p["rows"]==manifest(root/"round10") and p["seed"]==1234 and p["bootstrap"]==10000
            and lock["protocol"]==digest(out/"protocol.json") and p["primary"]
            and p["code"]==digest(Path(__file__).with_name("round11_lite.py")),
            "Cohort, source or protocol changed")
    names=p["arms"]
    require("fp18" in names and len(names)==len(set(names)) and not set(names)&set(REFS),
            "Unexpected control arms")
    cost={a:costs(decode(a)[1]) for a in names}
    records={r["key"]:r for r in lock["records"]}
    require(len(records)==len(lock["records"])==266 and set(records)=={r["key"] for r in p["rows"]},
            "Incomplete prediction files")
    for r in records.values():
        require(valid_hash(r["sha"]) and
                r["calls"]==sum(v["forwards"] for v in cost.values()) and
                r["tokens"]==sum(v["tokens"] for v in cost.values()),
                "Budget mismatch at "+r["key"])
    return out,p,records,cost


def collect(args):
    root,part,rows,records,names=args
    gt=labels(root,part,rows)
    hs,changed=[],[]
    for r in rows:
        key=r["key"]
        current=root/"round11/lite"/(key+".npz")
        prior=root/"round10"/r["folder"]/(key+".npz")
        require(digest(current)==records[key]["sha"] and digest(prior)==r["reference"],key)
        z=arrays(current)
        require(set(z)==set(names),"Prediction arms changed")
        with np.load(prior,allow_pickle=False) as q:
            maps=[z[a] for a in names]+[q[a] for a in REFS]
        y=gt(key)
        require(y.shape==(400 if part=="dense" else 1024,2048) and
                np.all((y<13)|(y==255)),"Label geometry "+key)
        hs.append(histograms(y,maps))
        changed.append(np.count_nonzero(z["fp18"]!=maps[-1]))
    return np.stack(hs),np.asarray(changed,dtype=np.int64)


def build(root,part,rows,records,names,n):
    blocks=[rows[j*len(rows)//n:(j+1)*len(rows)//n] for j in range(n)]
    with ProcessPoolExecutor(max_workers=n) as pool:
        batches=list(pool.map(collect,[(root,part,b,records,names) for b in blocks]))
    h,changed=[np.concatenate(v) for v in zip(*batches)]
    return dict(ids=np.array([r["key"] for r in rows]),groups=np.array([r["group"] for r in rows]),
                arms=np.array(names+REFS),regions=np.array(REGIONS),hist=h,
                fp18_changed_400x2048=changed)


def check_counts(r10,z,part,rows,names):
    historical=r10/("replica/paired.npz" if part=="replica" else f"ring/{part}_paired.npz")
    reference=arrays(historical)
    lookup={k:i for i,k in enumerate(reference["ids"])}
    n=len(rows)
    require(z["ids"].tolist()==[r["key"] for r in rows] and
            z["groups"].tolist()==[r["group"] for r in rows] and
            len(lookup)==n and set(z["ids"])==set(lookup) and
            z["arms"].tolist()==names+REFS and
            z["regions"].tolist()==reference["regions"].tolist()==REGIONS,"Changed evaluation set")
    idx=[lookup[k] for k in z["ids"]]
    require(np.array_equal(reference["groups"][idx],z["groups"]),"Different groups")
    h=z["hist"]
    require(h.shape==(n,len(names)+len(REFS),len(REGIONS),169)
            and h.dtype.kind in "iu" and h.min()>=0
            and np.array_equal(h[:,:,0],h[:,:,1]+h[:,:,3])
            and np.all(h[:,:,2]<=h[:,:,1]) and np.all(h[:,:,4]<=h[:,:,3]),"Region mismatch")
    for a in REFS:
        old=reference["hist"][idx,reference["arms"].tolist().index(a)]
        require(np.array_equal(h[:,z["arms"].tolist().index(a)],old),"R10 replay mismatch "+a)
    changed=z["fp18_changed_400x2048"]
    require(changed.shape==(n,) and changed.dtype.kind in "iu" and 0<=changed.min()
            and changed.max()<=400*2048,"Invalid pixel changes")
    diff=(h[:,names.index("fp18")]!=h[:,-1]).any(axis=(1,2))
    require(not np.any(diff&(changed==0)),"Identical outputs cannot have different counts")
    audit=dict(exact=not bool(changed.any()),changed_images=int(np.count_nonzero(changed)),
               changed_pixels=int(changed.sum()),denominator_400x2048=n*400*2048,
               changed_pct=100*float(changed.sum())/(n*400*2048),
               different_confusions=int(diff.sum()),by_id=dict(zip(z["ids"].tolist(),changed.tolist())))
    return digest(historical),audit


def protect(h,w,arms):
    c=h.reshape(len(h),len(arms),13,13)
    t=np.diagonal(c,axis1=2,axis2=3)
    u=c.sum(2)+c.sum(3)-t
    data=np.stack([t[:,:,RARE],u[:,:,RARE]],axis=2)
    counts=(w@data.reshape(len(h),-1)).reshape(len(w),len(arms),2,len(RARE))
    return dict(zip(arms,(100*(counts[:,:,0]/counts[:,:,1].clip(1)).mean(2)).T))


def summarize(z,names):
    h=z["hist"]
    w=weights(len(h))
    response=dict(n=len(h))
    arms=names+REFS
    for j,name in enumerate(REGIONS+["protected"]):
        scores=(replay(h[:,:,j],arms,w) if name!="protected" else protect(h[:,:,0],w,arms))
        delta={a+"-"+b:interval(scores[a]-scores[b]) for a,b in pairs(names)}
        floor={k:("lower_above_reference" if val[1]>FLOOR else
                  "upper_below_reference" if val[2]<FLOOR else "overlaps_reference")
               for k,val in delta.items() if k.endswith("-ring_taper") or k.endswith("-line")}
        response[name]=dict(mIoU={k:float(v[0]) for k,v in scores.items()},
                            delta_pp=delta,exploratory_floor=floor)
    return response


def run(root,score,workers):
    out,spec,records,cost=audit(root)
    names=spec["arms"]
    result=dict(primary=spec["primary"],code=digest(Path(__file__)),frozen=digest(out/"frozen.json"),
                bootstrap=10000,seed=1234,reference_pp=FLOOR,arms=names,controls=REFS,cost=cost,
                physical_forwards=sum(r["calls"] for r in records.values()),
                physical_tokens=sum(r["tokens"] for r in records.values()),
                score="13-class native pooled mIoU. Protected uses 3,4,6,7. Empty union scores zero. "
                "Paired 95% percentile intervals by route or image, pointwise, conditional on fixed models. "
                "The -1 pp reference for the two-sided interval is exploratory. "
                "Token lengths count inputs once per attention step.")
    for part in PARTS:
        rows=[r for r in spec["rows"] if r["part"]==part]
        path=out/(part+"_paired.npz")
        z=build(root,part,rows,records,names,min(workers,len(rows))) if score else arrays(path)
        ref,changes=check_counts(root/"round10",z,part,rows,names)
        summary=summarize(z,names)
        if score:
            with path.open("xb") as f:
                np.savez_compressed(f,**z)
        summary.update(reference=ref,paired=digest(path),fp18_vs_ring_taper=changes)
        result[part]=summary
        print(part,"fp18 changed pixels",changes["changed_pixels"],"full",summary["full"]["mIoU"],flush=True)
        for region in ("full","seam128"):
            for a in names:
                if decode(a)[0]!="fp" and decode(a)[1]==10:
                    d=summary[region]["delta_pp"]
                    print(part,region,a,"minus ring_taper",d[a+"-ring_taper"],"minus line",d[a+"-line"],flush=True)
    if score:
        with (out/"metrics.json").open("x") as f:
            json.dump(result,f,allow_nan=False,indent=2)
    else:
        require(compare(result,read(out/"metrics.json")),"Reported intervals changed")
        print("PASS lite costs, matched R10 baselines, fp18 changes and intervals")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["score","verify"])
    parser.add_argument("--workers",default=4,type=int)
    args=parser.parse_args()
    run(ROOT/("runs" if args.stage=="score" else "results"),args.stage=="score",args.workers)
