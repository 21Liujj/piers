"""Paired 13-class accuracy and half-turn consistency of compact circular policies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from round9_verify import arrays, interval, np, replay, weights, valid_hash
from round10_ring_score import histograms, compare
from round11_active import ROOT, REGIONS, digest, read, require
from round11_active_score import PARTS, labels
from round11_canon import sample, cohort
from round11_lite_score import protect, costs
from round11_q8_score import audit as q8_audit

ARMS=["ring10","orbit10","index10","index14"]
SHIFT=["ring10","index10","index14"]
REFS=["q8_bf10","fp18","line"]
ALL=ARMS+REFS
PAIRS=([("index10","ring10"),("index10","orbit10"),("orbit10","ring10"),
        ("index14","index10"),("index14","ring10"),("index14","orbit10")]+
       [(a,b) for a in ARMS for b in REFS])
AREA=400*2048


def audit(root):
    from round11_cyclic import sources, layout
    q8,lite,old,ref,_,_=q8_audit(root)
    out=root/"round11/cyclic"
    p,lock=read(out/"protocol.json"),read(out/"frozen.json")
    rec={r["key"]:r for r in lock["records"]}
    subset=sample(cohort(root))
    require(p["rows"]==old["rows"] and p["arms"]==ARMS and p["subset"]==subset
            and p["sha256"]==old["sha256"] and p["shift"]==SHIFT
            and p["layouts"]=={a:layout(a) for a in ARMS}
            and p["seed"]==1234 and p["bootstrap"]==10000 and p["primary"]
            and p["sources"]==sources() and lock["protocol"]==digest(out/"protocol.json")
            and len(rec)==len(lock["records"])==266 and set(rec)==set(ref),
            "Changed sources, cohort, subset or protocol")
    cost={a:costs(int(a[-2:])) for a in ARMS}
    for k,r in rec.items():
        acts=ARMS+(SHIFT if k in subset else [])
        require(valid_hash(r["sha"]) and r["calls"]==sum(cost[a]["forwards"] for a in acts)
                and r["tokens"]==sum(cost[a]["tokens"] for a in acts),"Budget mismatch "+k)
    return out,q8,lite,p,rec,cost


def collect(job):
    root,part,rows,rec,subset=job
    truth=labels(root,part,rows)
    result=[]
    for r in rows:
        k=r["key"]
        path=root/"round11/cyclic"/(k+".npz")
        require(digest(path)==rec[k]["sha"],"Prediction changed "+k)
        z=arrays(path)
        rotated=[a+"_180" for a in SHIFT] if k in subset else []
        require(set(z)==set(ARMS+rotated),"Arm mismatch "+k)
        y=truth(k)
        require(y.shape==(400 if part=="dense" else 1024,2048)
                and np.all((y==255)|(y<13)),"Native label geometry "+k)
        h=histograms(y,[z[a] for a in ARMS+rotated])
        flips=[np.count_nonzero(z[a]!=z[b]) for a,b in zip(SHIFT,rotated)]
        result.append((h[:len(ARMS)],h[len(ARMS):],flips))
    return result


def build(root,part,rows,rec,subset,n):
    with ProcessPoolExecutor(max_workers=n) as pool:
        jobs=[(root,part,rows[j*len(rows)//n:(j+1)*len(rows)//n],rec,subset) for j in range(n)]
        data=[r for block in pool.map(collect,jobs) for r in block]
    ids=[r["key"] for r in rows]
    return dict(ids=np.array(ids),groups=np.array([r["group"] for r in rows]),
                arms=np.array(ARMS),regions=np.array(REGIONS),hist=np.stack([r[0] for r in data]),
                shifted_ids=np.array([k for k in ids if k in subset]),shifted_arms=np.array(SHIFT),
                shifted_hist=np.stack([r[1] for r in data if len(r[1])]),
                changed=np.asarray([r[2] for r in data if r[2]],dtype=np.int64))


def controls(root,part,rows,q8,lite):
    refs={}
    cache={}
    for name,d in (("q8",q8),("lite",lite)):
        path=d/(part+"_paired.npz")
        z=arrays(path)
        refs[name]=digest(path)
        report=read(d/"metrics.json")
        require(refs[name]==report[part]["paired"] and digest(d/"frozen.json")==report["frozen"]
                and z["ids"].tolist()==[r["key"] for r in rows]
                and z["groups"].tolist()==[r["group"] for r in rows]
                and z["regions"].tolist()==REGIONS,"Unpaired "+name)
        for i,a in enumerate(z["arms"].tolist()):
            if a in cache:
                require(np.array_equal(z["hist"][:,i],cache[a]),"Historical mismatch "+a)
            cache[a]=z["hist"][:,i]
    path=root/"round10"/("replica/paired.npz" if part=="replica" else f"ring/{part}_paired.npz")
    old=arrays(path)
    idx=[old["ids"].tolist().index(r["key"]) for r in rows]
    require(np.array_equal(old["hist"][idx,old["arms"].tolist().index("line")],cache["line"])
            and old["groups"][idx].tolist()==[r["group"] for r in rows],"R10 line changed")
    refs["r10"]=digest(path)
    return np.stack([cache[a] for a in REFS],axis=1),refs


def check_hist(h,n,m):
    require(h.shape==(n,m,5,169) and h.dtype.kind in "iu" and h.min()>=0
            and np.array_equal(h[:,:,0],h[:,:,1]+h[:,:,3])
            and np.all(h[:,:,2]<=h[:,:,1]) and np.all(h[:,:,4]<=h[:,:,3]),"Bad counts")


def summarize(z,part,rows,subset,control):
    n=len(rows)
    ids=[r["key"] for r in rows]
    idx=[i for i,k in enumerate(ids) if k in subset]
    require(z["ids"].tolist()==ids and len(idx)==12 and len(set(ids))==n
            and z["groups"].tolist()==[r["group"] for r in rows]
            and z["arms"].tolist()==ARMS and z["regions"].tolist()==REGIONS
            and z["shifted_arms"].tolist()==SHIFT
            and z["shifted_ids"].tolist()==[ids[i] for i in idx],"Sample mismatch")
    h=np.concatenate([z["hist"],control],axis=1)
    sh,flip=z["shifted_hist"],z["changed"]
    check_hist(h,n,len(ALL))
    check_hist(sh,12,len(SHIFT))
    before=h[idx][:,[ARMS.index(a) for a in SHIFT]]
    bound=1 if part=="dense" else 3
    dist=np.abs(before.astype(np.int64)-sh.astype(np.int64)).sum(-1)
    require(flip.shape==(12,3) and flip.dtype.kind in "iu" and 0<=flip.min()
            and flip.max()<=AREA and np.all(dist<=2*bound*flip[:,:,None])
            and np.array_equal(before.reshape(12,3,5,13,13).sum(-1),
                               sh.reshape(12,3,5,13,13).sum(-1)),"Unpaired rotations")
    w,ws=weights(n),weights(12)
    rates=dict(zip(SHIFT,(100*(ws@flip)/(12*AREA)).T))
    st=dict(n=12,pixels=12*AREA,changed_pixels=dict(zip(SHIFT,flip.sum(0).tolist())),
            changed_images=dict(zip(SHIFT,(flip>0).sum(0).tolist())),
            max_pixels=dict(zip(SHIFT,flip.max(0).tolist())),
            pct={a:interval(x) for a,x in rates.items()},
            delta_pp={a+"-"+b:interval(rates[a]-rates[b]) for a,b in PAIRS if a in SHIFT and b in SHIFT})
    result=dict(n=n,stability_180=st)
    for j,name in enumerate(REGIONS+["protected"]):
        def values(x,arms,draws):
            if name=="protected":
                return protect(x[:,:,0],draws,arms)
            return replay(x[:,:,j],arms,draws)
        v=values(h,ALL,w)
        pre,post=[values(x,SHIFT,ws) for x in (before,sh)]
        result[name]=dict(mIoU={k:float(s[0]) for k,s in v.items()},
            delta_pp={a+"-"+b:interval(v[a]-v[b]) for a,b in PAIRS},
            subset_180_minus_original_pp={a:interval(post[a]-pre[a]) for a in SHIFT})
    return result


def run(score,n):
    root=ROOT/("runs" if score else "results")
    out,q8,lite,p,rec,cost=audit(root)
    report=dict(primary=p["primary"],code=digest(Path(__file__)),frozen=digest(out/"frozen.json"),
                seed=1234,bootstrap=10000,arms=ARMS,controls=REFS,cost=cost,
                physical_forwards=sum(r["calls"] for r in rec.values()),
                physical_tokens=sum(r["tokens"] for r in rec.values()),
                scope="Q8 storage with BF16 compute. Native 13-class pooled mIoU. Protected classes "
                "3,4,6,7. Empty union contributes zero. Paired pointwise 95% intervals by site or image. "
                "Stability is changed 400x2048 hard labels on 12 rerun inputs per cohort after unroll.")
    for part in PARTS:
        rows=[r for r in p["rows"] if r["part"]==part]
        f=out/(part+"_paired.npz")
        control,refs=controls(root,part,rows,q8,lite)
        z=build(root,part,rows,rec,p["subset"],n) if score else arrays(f)
        d=summarize(z,part,rows,p["subset"],control)
        if score:
            with f.open("xb") as dst:
                np.savez_compressed(dst,**z)
        d.update(paired=digest(f),references=refs)
        report[part]=d
        print(part,"full",d["full"]["mIoU"],"index10-ring10",
              d["full"]["delta_pp"]["index10-ring10"],flush=True)
        print(part,"180",d["stability_180"],flush=True)
    if score:
        with (out/"metrics.json").open("x") as f:
            json.dump(report,f,allow_nan=False,indent=2)
    else:
        require(compare(report,read(out/"metrics.json")),"Changed results")
        print("PASS compact circular budgets, controls, 180-degree changes and paired intervals")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["score","verify"])
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    require(1<=args.workers<=80,"Invalid worker count")
    run(args.stage=="score",args.workers)
