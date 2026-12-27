"""Score already frozen folded and ordinary streams. Offline verification uses NumPy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from round9_verify import arrays, interval, np, replay, weights, valid_hash
from round10_ring_score import histograms, compare
from round11_active import ROOT, REGIONS, digest, read, require
from round11_active_score import PARTS, labels
from round11_link_class import CLASSES
from round11_lite_score import audit as lite_audit, costs, protect, REFS

ARMS = ["fp18","bf18","bf10"]
FOLDED = ["fold_"+a for a in ARMS]
ALL = FOLDED + ARMS + REFS
PAIRS = [(f,b) for f,a in zip(FOLDED,ARMS) for b in [a]+REFS]+[
    ("fold_bf18","fold_fp18"), ("fold_bf10","fold_bf18")]
KEYS = [a+"-"+b for a,b in PAIRS]
INDEX = [(ALL.index(a),ALL.index(b)) for a,b in PAIRS]


def audit(root):
    lite,spec,controls,_=lite_audit(root)
    out=root/"round11/fold"
    p,lock=read(out/"protocol.json"),read(out/"frozen.json")
    names=["round11_fold_eval.py","round11_fold.py","round11_lite.py"]
    require(p["sources"]=={k:digest(Path(__file__).with_name(k)) for k in names}
            and lock["protocol"]==digest(out/"protocol.json") and p["rows"]==spec["rows"]
            and p["arms"]==ARMS and set(ARMS)<=set(spec["arms"])
            and p["bootstrap"]==10000 and p["seed"]==1234
            and all(p["windows"][k]==spec["config"]["windows"][k] for k in ("10","18")),
            "Source, cohort, budget or windows changed")
    records={r["key"]:r for r in lock["records"]}
    require(len(records)==len(lock["records"])==266 and set(records)==set(controls),"Fold cohort")
    for r in records.values():
        require(valid_hash(r["sha"]) and r["calls"]==46
                and r["tokens"]==sum(costs(n)["tokens"] for n in [18,18,10]),"Fold budget")
    arch=lock["architecture"]
    require(arch["inner_dim"]==256 and arch["macs_before"]==13958643712
            and arch["macs_after"]==1073741824 and arch["concat_elements_removed"]==50331648
            and arch["model_params_before"]-arch["model_params_after"]==197120
            and arch["decoder_params_before"]-arch["decoder_params_after"]==197120
            and arch["fp"]["parameters"]==arch["bf"]["parameters"]==arch["model_params_after"],
            "Unexpected decoder architecture")
    return out,lite,p,records,controls,arch


def collect(job):
    root,part,rows,records,controls=job
    gt=labels(root,part,rows)
    hist,changes=[],[]
    for row in rows:
        k=row["key"]
        f=root/"round11/fold"/(k+".npz")
        l=root/"round11/lite"/(k+".npz")
        r=root/"round10"/row["folder"]/(k+".npz")
        require(digest(f)==records[k]["sha"] and digest(l)==controls[k]["sha"]
                and digest(r)==row["reference"],"Prediction changed "+k)
        with np.load(f) as a,np.load(l) as b,np.load(r) as c:
            require(set(a)==set(ARMS),"Folded arms "+k)
            maps=[a[x] for x in ARMS]+[b[x] for x in ARMS]+[c[x] for x in REFS]
        y=gt(k)
        require(y.shape==(400 if part=="dense" else 1024,2048)
                and np.all((y<13)|(y==255)),"Native labels "+k)
        hist.append(histograms(y,maps))
        changes.append([np.count_nonzero(maps[i]!=maps[j]) for i,j in INDEX])
    return np.stack(hist),np.array(changes,dtype=np.int64)


def build(root,part,rows,records,controls,n):
    jobs=[(root,part,rows[j*len(rows)//n:(j+1)*len(rows)//n],records,controls) for j in range(n)]
    with ProcessPoolExecutor(max_workers=n) as pool:
        blocks=list(pool.map(collect,jobs))
    h,changes=[np.concatenate(x) for x in zip(*blocks)]
    return dict(ids=np.array([r["key"] for r in rows]),groups=np.array([r["group"] for r in rows]),
                arms=np.array(ALL),regions=np.array(REGIONS),contrasts=np.array(KEYS),
                hist=h,changed_400x2048=changes)


def check_counts(z,root,part,rows):
    n=len(rows)
    h=z["hist"]
    flips=z["changed_400x2048"]
    require(z["ids"].tolist()==[r["key"] for r in rows]
            and z["groups"].tolist()==[r["group"] for r in rows]
            and z["arms"].tolist()==ALL and z["regions"].tolist()==REGIONS
            and z["contrasts"].tolist()==KEYS and h.shape==(n,len(ALL),len(REGIONS),169)
            and h.dtype.kind in "iu" and h.min()>=0 and np.array_equal(h[:,:,0],h[:,:,1]+h[:,:,3])
            and np.all(h[:,:,2]<=h[:,:,1]) and np.all(h[:,:,4]<=h[:,:,3])
            and flips.shape==(n,len(KEYS)) and flips.dtype.kind in "iu"
            and flips.min()>=0 and flips.max()<=400*2048,"Invalid counts")
    for j,(a,b) in enumerate(INDEX):
        diff=np.any(h[:,a]!=h[:,b],axis=(1,2))
        require(not np.any((flips[:,j]==0)&diff),"Different counts for identical maps")
        # Each changed model pixel projects to at most three native pixels.
        bound=1 if part=="dense" else 3
        l1=np.abs(h[:,a,0].astype(np.int64)-h[:,b,0].astype(np.int64)).sum(1)
        require(np.all(l1<=2*bound*flips[:,j]),"Inconsistent raw change count")
    path=root/"round10"/("replica/paired.npz" if part=="replica" else f"ring/{part}_paired.npz")
    old=arrays(path)
    by_id={k:i for i,k in enumerate(old["ids"])}
    require(set(by_id)==set(z["ids"]) and old["regions"].tolist()==REGIONS,"R10 cohort")
    idx=[by_id[k] for k in z["ids"]]
    require(np.array_equal(old["groups"][idx],z["groups"]),"R10 groups")
    for a in REFS:
        require(np.array_equal(h[:,ALL.index(a)],old["hist"][idx,old["arms"].tolist().index(a)]),
                "R10 control mismatch "+a)
    return digest(path)


def summarize(z):
    h=z["hist"]
    n=len(h)
    w=weights(n)
    stats=dict(n=n)
    for j,region in enumerate(REGIONS+["protected"]):
        scores=protect(h[:,:,0],w,ALL) if region=="protected" else replay(h[:,:,j],ALL,w)
        stats[region]=dict(mIoU={a:float(v[0]) for a,v in scores.items()},
            delta_pp={a+"-"+b:interval(scores[a]-scores[b]) for a,b in PAIRS})
    cm=h[:,:,0].reshape(n,len(ALL),13,13)
    tp=np.diagonal(cm,axis1=2,axis2=3)
    data=np.stack([tp,cm.sum(3),cm.sum(3)+cm.sum(2)-tp],axis=2)
    pool=(w@data.reshape(n,-1)).reshape(len(w),len(ALL),3,13)
    hits,truth,union=pool[:,:,0],pool[:,:,1],pool[:,:,2]
    iou=100*hits/union.clip(1)
    acc=100*hits.sum(2)/truth.sum(2)
    stats["class_iou_pct"]={a:dict(zip(CLASSES,iou[0,j].tolist())) for j,a in enumerate(ALL)}
    stats["class_recall_pct"]={a:dict(zip(CLASSES,(100*hits[0,j]/truth[0,j].clip(1)).tolist()))
                               for j,a in enumerate(ALL)}
    stats["pixel_accuracy_pct"]=dict(zip(ALL,acc[0].tolist()))
    stats["class_iou_delta_pp"]={}
    stats["pixel_accuracy_delta_pp"]={}
    stats["raw_flip"]={}
    changed=z["changed_400x2048"]
    rates=100*(w@changed)/(n*400*2048)
    for j,(a,b) in enumerate(INDEX):
        key=KEYS[j]
        stats["class_iou_delta_pp"][key]={c:interval(iou[:,a,k]-iou[:,b,k])
                                           for k,c in enumerate(CLASSES)}
        stats["pixel_accuracy_delta_pp"][key]=interval(acc[:,a]-acc[:,b])
        stats["raw_flip"][key]=dict(pixels=int(changed[:,j].sum()),denominator=n*400*2048,
            images=int(np.count_nonzero(changed[:,j])),pct=interval(rates[:,j]))
    return stats


def run(root,score,n):
    out,lite,p,records,controls,arch=audit(root)
    result=dict(code=digest(Path(__file__)),frozen=digest(out/"frozen.json"),
                controls=digest(lite/"frozen.json"),primary=p["primary"],architecture=arch,
                physical_forwards=sum(r["calls"] for r in records.values()),
                physical_tokens=sum(r["tokens"] for r in records.values()),
                arms=ALL,seed=1234,bootstrap=10000,
                metrics="Pooled 13-class native mIoU and pixel accuracy, empty class denominator "
                        "scores zero. Raw class changes use 400x2048, including ignored pixels. "
                        "Pointwise paired percentile 95% intervals by route or image.")
    for part in PARTS:
        rows=[r for r in p["rows"] if r["part"]==part]
        file=out/(part+"_paired.npz")
        z=build(root,part,rows,records,controls,min(n,len(rows))) if score else arrays(file)
        ref=check_counts(z,root,part,rows)
        s=summarize(z)
        if score:
            with file.open("xb") as f:
                np.savez_compressed(f,**z)
        s.update(reference=ref,paired=digest(file))
        result[part]=s
        print(part,s["full"]["mIoU"],flush=True)
        for a,b in zip(FOLDED,ARMS):
            k=a+"-"+b
            print(part,k,s["full"]["delta_pp"][k],"raw change %",s["raw_flip"][k]["pct"],
                  "vs R10 ring_taper",s["full"]["delta_pp"][a+"-ring_taper"],flush=True)
    if score:
        with (out/"metrics.json").open("x") as f:
            json.dump(result,f,allow_nan=False,indent=2)
    else:
        require(compare(result,read(out/"metrics.json")),"Folded metrics mismatch")
        print("PASS folded architecture, R10 controls, paired regions, classes and flips")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["score","verify"])
    p.add_argument("--workers",type=int,default=4)
    opt=p.parse_args()
    require(opt.workers>0,"Positive workers required")
    run(ROOT/("runs" if opt.stage=="score" else "results"),opt.stage=="score",opt.workers)
