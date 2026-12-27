"""Score the frozen one-window policies, or replay paired histograms with NumPy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from round9_verify import arrays, interval, np, replay, weights
from round10_ring_score import histograms, compare
from round11_active import (ROOT, ARMS, CANDIDATES, POLICIES, PRECISE, REGIONS, choose,
                            digest, manifest, read, require, windows)

PARTS = ["syn","replica","dense"]
RARE = [3,4,6,7]
PAIRS = ([("value",k) for k in ARMS if k!="value"] +
         [(k,"base") for k in ARMS if k not in ("base","value")] +
         [(k,"entropy") for k in ("center","dispersion","balanced_entropy","native")])


def labels(root,part,rows):
    # Workers each receive a shard. Validate its exact membership before the
    # historical scorer checks the complete cohort against its label index.
    cohort=[r for r in manifest(root/"round10") if r["part"]==part]
    index={r["key"]:r for r in cohort}
    require(len({r["key"] for r in rows})==len(rows) and
            all(index.get(r["key"])==r for r in rows),"Worker shard mismatch")
    rows=cohort
    if part=="replica":
        from round9_fusion import truth, label
        old=[r for r in read(root/"round9/views/protocol.json")["rows"] if r["part"]=="fit"]
        require({r["image_id"]:r["route"] for r in old}=={r["key"]:r["group"] for r in rows},
                "Wrong replication set")
        refs=truth(old,True)
        return lambda k:label(refs[k])
    from round9_i2_rope_score import native_truth
    return native_truth(part,rows)


def block(args):
    root,part,rows,records=args
    gt=labels(root,part,rows)
    out=root/"round11/active"
    xx,yy=windows()
    mats,plans,features,flips=[],[],[],[]
    for r in rows:
        k=r["key"]
        pred,plan=out/(k+".npz"),out/(k+"_plan.npz")
        prior=root/"round10"/r["folder"]/(k+".npz")
        require(digest(pred)==records[k]["sha"] and digest(plan)==records[k]["plan"]
                and digest(prior)==r["reference"],"Changed prediction "+k)
        masks,order=arrays(pred),arrays(plan)
        picks=choose(order["scores"])
        require(order["ids"].tolist()==picks and set(masks)==set(ARMS),"Plan changed "+k)
        with np.load(prior) as ref:
            require(np.array_equal(masks["base"],ref["ring_taper"]) and
                    np.array_equal(masks["ring"],ref["ring"]),"R10 baseline mismatch")
        y=gt(k)
        require(y.shape==(400 if part=="dense" else 1024,2048) and
                np.all((y==255)|(y<13)),"Unexpected labels")
        mats.append(histograms(y,[masks[a] for a in ARMS]))
        plans.append(picks)
        features.append(order["scores"])
        changes=[]
        ix=np.arange(len(y))*400//len(y)
        base=masks["base"][ix]
        for arm,j in zip(ARMS[2:],picks+[picks[-1]]*2):
            outside=masks[arm]!=masks["base"]
            outside[np.ix_(yy[j],xx[j])]=False
            require(not outside.any(),"Modified outside crop")
            if arm in POLICIES:
                require(np.array_equal(masks[arm],masks[POLICIES[picks.index(j)]]),
                        "Same window produced two different outputs")
            a=masks[arm][ix]
            valid=(a!=base)&(y!=255)
            changes.append([int(valid.sum()),int(((a==y)&valid).sum()),int(((base==y)&valid).sum())])
        flips.append(changes)
    return dict(ids=[r["key"] for r in rows],groups=[r["group"] for r in rows],hist=mats,
                plan=plans,scores=features,change=flips)


def build(root,part,rows,records,workers):
    # Contiguous shards preserve protocol order.
    batches=[rows[i*len(rows)//workers:(i+1)*len(rows)//workers] for i in range(workers)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pieces=list(pool.map(block,[(root,part,b,records) for b in batches]))
    return {k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]}


def verify(z,r10,part,rows,records):
    n=len(rows)
    path=r10/("replica/paired.npz" if part=="replica" else f"ring/{part}_paired.npz")
    old=arrays(path)
    require(z["ids"].tolist()==[r["key"] for r in rows] and
            z["groups"].tolist()==[r["group"] for r in rows] and
            z["arms"].tolist()==ARMS and z["regions"].tolist()==REGIONS and
            z["plan"].shape==(n,len(POLICIES)) and z["scores"].shape==(n,4,len(CANDIDATES)) and
            z["change"].shape==(n,len(ARMS)-2,3) and z["change"].min()>=0 and
            np.all(z["change"][:,:,0]>=z["change"][:,:,1:].sum(2)),"Invalid archive")
    ids={k:i for i,k in enumerate(old["ids"])}
    require(len(ids)==n and set(ids)==set(z["ids"]),"Wrong R10 cohort")
    idx=[ids[k] for k in z["ids"]]
    require(np.array_equal(old["groups"][idx],z["groups"]) and
            old["regions"].tolist()==REGIONS,"R10 labels changed")
    h=z["hist"]
    require(h.shape==(n,len(ARMS),5,169) and np.issubdtype(h.dtype,np.integer)
            and h.min()>=0 and np.array_equal(h[:,:,0],h[:,:,1]+h[:,:,3])
            and np.all(h[:,:,2]<=h[:,:,1]) and np.all(h[:,:,4]<=h[:,:,3]),"Bad region counts")
    for j,key in enumerate(("ring","ring_taper")):
        require(np.array_equal(h[:,j],old["hist"][idx,old["arms"].tolist().index(key)]),
                "Historical counts changed")
    hits=np.trace(h[:,:,0].reshape(n,len(ARMS),13,13),axis1=2,axis2=3)
    require(np.array_equal(hits[:,2:]-hits[:,1:2],z["change"][:,:,1]-z["change"][:,:,2]),
            "Net corrections do not match confusion counts")
    for i,k in enumerate(z["ids"]):
        picks=choose(z["scores"][i])
        count=len(set(picks))+1
        require(picks==z["plan"][i].tolist() and records[k]["calls"]==18+count
                and records[k]["tokens"]==9216+count*1024,"Mismatched observations")
    return digest(path)


def protected(h,w):
    c=h.reshape(len(h),len(ARMS),13,13)
    tp=np.diagonal(c,axis1=2,axis2=3)
    union=c.sum(2)+c.sum(3)-tp
    x=np.stack([tp[:,:,RARE],union[:,:,RARE]],axis=2)
    pooled=(w@x.reshape(len(h),-1)).reshape(len(w),len(ARMS),2,len(RARE))
    return dict(zip(ARMS,(100*(pooled[:,:,0]/pooled[:,:,1].clip(1)).mean(2)).T))


def summarize(z):
    h,idx=z["hist"],z["plan"]
    w=weights(len(h))
    result=dict(n=len(h),same_as_value={k:int((idx[:,i]==idx[:,-1]).sum())
                for i,k in enumerate(POLICIES[:-1])},
                changes=dict(zip(ARMS[2:],z["change"].sum(0).tolist())))
    for j,k in enumerate(REGIONS+["protected"]):
        scores=protected(h[:,:,0],w) if k=="protected" else replay(h[:,:,j],ARMS,w)
        result[k]=dict(mIoU={a:float(b[0]) for a,b in scores.items()},
                       delta_pp={a+"-"+b:interval(scores[a]-scores[b]) for a,b in PAIRS})
    return result


def run(root,score,workers):
    r10=root/"round10"
    out=root/"round11/active"
    spec,lock=read(out/"protocol.json"),read(out/"frozen.json")
    records={r["key"]:r for r in lock["records"]}
    require(lock["protocol"]==digest(out/"protocol.json") and spec["rows"]==manifest(r10)
            and len(records)==len(lock["records"])==266 and spec["precision"]==PRECISE
            and spec["protected"]==RARE and spec["seed"]==1234 and spec["bootstrap"]==10000
            and spec["arms"]==ARMS and spec["policies"]==POLICIES and spec["regions"]==REGIONS
            and spec["candidates"]==[list(v) for v in CANDIDATES]
            and spec["code"]==digest(Path(__file__).with_name("round11_active.py"))
            and spec["ring_code"]==digest(Path(__file__).with_name("round10_ring.py")),
            "Changed inference or cohort")
    result=dict(code=digest(Path(__file__)),frozen=digest(out/"frozen.json"),
                primary=spec["primary"],secondary=spec["secondary"],seed=1234,bootstrap=10000,
                physical_forwards=sum(r["calls"] for r in records.values()),
                change_columns=["changed_valid","wrong_to_right","right_to_wrong"],
                description="Pooled native 13-class mIoU. Protected uses 3,4,6,7. Empty union scores zero. "
                            "Paired image or route bootstrap. Pointwise 95% intervals in pp.")
    for part in PARTS:
        rows=[r for r in spec["rows"] if r["part"]==part]
        path=out/(part+"_paired.npz")
        if score:
            z=dict(arms=np.array(ARMS),regions=np.array(REGIONS),
                   **build(root,part,rows,records,min(workers,len(rows))))
        else:
            z=arrays(path)
        prior=verify(z,r10,part,rows,records)
        report=result[part]=summarize(z)
        if score:
            with path.open("xb") as f:
                np.savez_compressed(f,**z)
        report.update(prior=prior,paired=digest(path))
        for region in ("full","protected"):
            d=report[region]["delta_pp"]
            print(part,region,"value-entropy",d["value-entropy"],"value-base",d["value-base"],
                  "value-native",d["value-native"],flush=True)
    if score:
        with (out/"metrics.json").open("x") as f:
            json.dump(result,f,indent=2,allow_nan=False)
    else:
        require(compare(result,read(out/"metrics.json")),"Reported results differ")
        print("PASS plans, budgets, R10 paired counts, confusion totals, corrections and intervals")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["score","verify"])
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    run(ROOT/("runs" if args.mode=="score" else "results"),args.mode=="score",args.workers)
