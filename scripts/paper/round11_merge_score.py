"""Test the merged compact Q,V export against the unmerged folded model."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from round9_verify import arrays, interval, np, replay, weights, valid_hash
from round10_ring_score import histograms, compare
from round11_active import ROOT, REGIONS, digest, read, require
from round11_active_score import PARTS, labels
from round11_fold_score import audit
from round11_lite import save
from round11_merge import sources

ARMS=["merge_bf10","fold_bf10","bf10","fp18"]


def collect(job):
    root,part,rows,records,fold=job
    gt=labels(root,part,rows)
    h,changed=[],[]
    for row in rows:
        k=row["key"]
        f,r=[root/"round11"/name/(k+".npz") for name in ("merge","fold")]
        require(digest(f)==records[k]["sha"] and digest(r)==fold[k]["sha"],k)
        with np.load(f) as a,np.load(r) as b:
            x,y=a["bf10"],b["bf10"]
        h.append(histograms(gt(k),[x,y]))
        changed.append(np.count_nonzero(x!=y))
    return np.stack(h),np.array(changed)


def run(score,n):
    root=ROOT/("runs" if score else "results")
    folder,_,spec,fold,_,_=audit(root)
    out=root/"round11/merge"
    exp,proto,lock=[read(out/(k+".json")) for k in ("export","protocol","frozen")]
    records={r["key"]:r for r in lock["records"]}
    require(exp["sources"]==sources() and valid_hash(exp["sha256"]) and valid_hash(exp["checkpoint"])
            and exp["packed"]["parameters"]==42047838-197120-sum(16*d[0] for d in exp["dims"])
            and proto["rows"]==spec["rows"] and proto["seed"]==1234 and proto["bootstrap"]==10000
            and proto["export"]==digest(out/"export.json") and lock["protocol"]==digest(out/"protocol.json")
            and set(records)==set(fold) and len(lock["records"])==266 and
            all(valid_hash(r["sha"]) and r["calls"]==10 and r["tokens"]==2560 for r in records.values()),
            "Incomplete merge or changed protocol")
    result=dict(code=digest(Path(__file__)),frozen=digest(out/"frozen.json"),primary=proto["primary"])
    for part in PARTS:
        rows=[r for r in proto["rows"] if r["part"]==part]
        f=out/(part+"_paired.npz")
        if score:
            with ProcessPoolExecutor(max_workers=n) as pool:
                jobs=[(root,part,rows[j*len(rows)//n:(j+1)*len(rows)//n],records,fold) for j in range(n)]
                hist,changed=[np.concatenate(v) for v in zip(*pool.map(collect,jobs))]
            with f.open("xb") as dest:
                np.savez_compressed(dest,ids=[r["key"] for r in rows],hist=hist,changed=changed)
        ref=folder/f.name
        old,z=arrays(ref),arrays(f)
        a=old["arms"].tolist()
        h=z["hist"]
        c=z["changed"]
        require(z["ids"].tolist()==old["ids"].tolist()==[r["key"] for r in rows]
                and h.shape==(len(rows),2,5,169) and np.array_equal(h[:,:,0],h[:,:,1]+h[:,:,3])
                and np.array_equal(h[:,1],old["hist"][:,a.index(ARMS[1])]) and
                c.shape==(len(rows),) and 0<=c.min() and c.max()<=400*2048 and
                np.array_equal(h[c==0,0],h[c==0,1]),"Unpaired controls")
        h=np.concatenate([h,old["hist"][:,[a.index(s) for s in ARMS[2:]]]],axis=1)
        w=weights(len(rows))
        result[part]=dict(paired=digest(f),reference=digest(ref),
                         flip_pct=interval(100*(w@c)/(len(rows)*400*2048)))
        for j,region in enumerate(REGIONS):
            v=replay(h[:,:,j],ARMS,w)
            result[part][region]=dict(mIoU={a:float(v[a][0]) for a in ARMS},
                delta_pp={ARMS[0]+"-"+b:interval(v[ARMS[0]]-v[b]) for b in ARMS[1:]})
        print(part,result[part]["full"],flush=True)
    if score:
        save(out/"metrics.json",result)
    else:
        require(compare(result,read(out/"metrics.json")),"Metrics changed")
        print("PASS fused Q,V weights, folded controls, paired changes and intervals")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["score","verify"])
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    require(1<=args.workers<=80,"Invalid worker count")
    run(args.stage=="score",args.workers)
