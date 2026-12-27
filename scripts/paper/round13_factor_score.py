"""Room-paired factorial analysis at identical memory and observation budgets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from round9_verify import arrays, interval, np, valid_hash, weights
from round10_ring_score import compare
from round13_factor import ROOT, ARMS, METHODS, H, W, digest, read, require, save, spec
from round13_transfer_score import LABELS, CLASSES, label, split

REGIONS=["full","seam64","interior"]
AREA=np.array([W,128,W-128])*H
PRIMARY=["c4-c2","c4_index-c4"]


def audit(root):
    out=root/"round13/factor"
    p,lock=read(out/"protocol.json"),read(out/"frozen.json")
    records=lock["records"]
    require(p==spec(root,p["workers"]) and lock["protocol"]==digest(out/"protocol.json")
            and ARMS==["c2","c4","c2_index","c4_index"] and METHODS==["raw","macro","balanced"]
            and [v["key"] for v in records]==[r["key"] for r in p["rows"]]
            and len(set(v["key"] for v in records))==373 and all(valid_hash(v["sha"]) for v in records),
            "Factorial protocol or data changed")
    return out,p,records


def collect(job):
    out,labels,meta,rec=job
    k=rec["key"]
    path=out/(k+".npz")
    require(digest(path)==rec["sha"] and meta["id"]==k and meta["area"]=="area5",k)
    with np.load(path,allow_pickle=False) as f:
        pred=f["pred"]
    require(pred.shape==(4,3,H,W) and pred.dtype==np.uint8 and pred.max()<8,"Invalid maps "+k)
    y,sha=label(labels,meta)
    valid=y!=255
    col=np.flatnonzero(valid)%W
    inside=(col>=64)&(col<W-64)
    offset=8*y[valid].astype(np.int64)+64*inside
    def hist(m):
        a,b=np.bincount(offset+m[valid],minlength=128).reshape(2,8,8)
        return np.stack([a+b,a,b])
    h=np.stack([hist(m) for m in pred.reshape(12,-1)]).reshape(4,3,3,8,8)
    return h,sha


def build(out,labels,rows,records,n):
    meta={r["id"]:r for r in split("heldout")}
    jobs=[(out,labels,meta[r["key"]],r) for r in records]
    with ProcessPoolExecutor(max_workers=n) as pool:
        h,sha=zip(*pool.map(collect,jobs))
    return dict(ids=np.array([r["key"] for r in rows]),groups=np.array([r["group"] for r in rows]),
        arms=np.array(ARMS),methods=np.array(METHODS),regions=np.array(REGIONS),
        classes=np.array(CLASSES),hist=np.stack(h),gt_sha=np.array(sha))


def validate(out,z,rows):
    h=z["hist"]
    ids=[r["key"] for r in rows]
    require(z["ids"].tolist()==ids and z["groups"].tolist()==[r["group"] for r in rows]
            and z["arms"].tolist()==ARMS and z["methods"].tolist()==METHODS
            and z["regions"].tolist()==REGIONS and z["classes"].tolist()==CLASSES
            and h.shape==(373,4,3,3,8,8) and h.dtype.kind=="i" and h.min()>=0
            and np.array_equal(h[:,:,:,0],h[:,:,:,1]+h[:,:,:,2])
            and np.all(h.sum((-1,-2))<=AREA) and np.all(h.sum(-1)==h[:,:1,:1].sum(-1)),
            "Malformed regions or class supports")
    refs={}
    for name in ("indoor","transfer"):
        d=out.parent/name
        f=d/"paired.npz"
        report=read(d/"metrics.json")
        refs[name]=digest(f)
        require(refs[name]==report["paired"],"Historical ledger changed "+name)
        old=arrays(f)
        idx=[ids.index(k) for k in old["ids"]]
        require(len(set(idx))==len(idx)==(134 if name=="indoor" else 373)
                and np.array_equal(old["gt_sha"],z["gt_sha"][idx]),"GT shift "+name)
        key=old["arms"].tolist()
        if name=="indoor":
            require(old["regions"].tolist()==REGIONS,"Earlier region order")
            for a in ("c2","c4","c4_index"):
                require(np.array_equal(h[idx,ARMS.index(a),0],old["hist"][:,key.index(a)]),
                        "Earlier 134 raw counts "+a)
            seen=np.isin(ids,old["ids"])
        else:
            require(np.array_equal(old["groups"],z["groups"][idx]),"Room groups changed")
            for j,m in enumerate(METHODS):
                require(np.array_equal(h[idx,3,j,0],old["hist"][:,key.index("c4_index_"+m)]),
                        "Earlier 373 C4 indexed counts "+m)
            require(np.array_equal(h[idx,0,0,0].sum(-1),old["hist"][:,key.index("legacy18_raw")].sum(-1)),
                    "Legacy18 label counts")
    return refs,seen


def effects(y):
    # Cells in order (C2, ordinal), (C4, ordinal), (C2, indexed), (C4, indexed).
    a,b,c,d=y.T
    return {"c4-c2":interval(b-a),"c4_index-c4":interval(d-b),
            "c4_index-c2_index":interval(d-c),"c2_index-c2":interval(c-a),
            "c4_index-c2":interval(d-a),
            "direction":interval(((b-a)+(d-c))/2),
            "position":interval(((c-a)+(d-b))/2),
            "interaction":interval((d-c)-(b-a))}


def values(y):
    return dict(zip(ARMS,y[0].tolist()))


def quality(h,w,detail=True):
    tp=np.diagonal(h,axis1=2,axis2=3)
    truth=h.sum(3)
    union=truth+h.sum(2)-tp
    data=np.stack([tp,truth,union],axis=2)
    pooled=(w@data.reshape(len(h),-1)).reshape(len(w),4,3,8)
    t,g,u=[pooled[:,:,j] for j in range(3)]
    iou=100*t/u.clip(1)
    macro=iou.mean(2)
    result=dict(mIoU=values(macro),delta_pp=effects(macro),
                mIoU_interval={a:interval(x) for a,x in zip(ARMS,macro.T)})
    if detail:
        acc=100*t.sum(2)/g.sum(2).clip(1)
        rare=iou[:,:,[4,7]].mean(2)
        result.update(pixel_accuracy=values(acc),accuracy_delta_pp=effects(acc),
            rare_mIoU=values(rare),rare_delta_pp=effects(rare),
            classes={k:dict(iou=values(iou[:,:,j]),delta_pp=effects(iou[:,:,j]))
                     for j,k in enumerate(CLASSES)})
    return result


def sampling(groups):
    rooms,idx=np.unique(groups,return_inverse=True)
    return len(rooms),weights(len(rooms))[:,idx]


def summarize(z,seen):
    n,w=sampling(z["groups"])
    h=z["hist"]
    require(n==68,"Changed number of Area5 room-name groups")
    result=dict(images=len(h),rooms=n,subsets={})
    for i,name in enumerate(REGIONS):
        g=h[:,0,0,i].sum((0,2))
        result[name]=dict(valid_pixels=int(g.sum()),support=dict(zip(CLASSES,g.tolist())),
            **{m:quality(h[:,:,j,i],w) for j,m in enumerate(METHODS)})
    for k,ix in (("earlier_134",seen),("remaining_239",~seen)):
        count,v=sampling(z["groups"][ix])
        result["subsets"][k]=dict(images=int(ix.sum()),rooms=count,
            **{name:quality(h[ix,:,0,j],v,False) for j,name in enumerate(REGIONS)})
    return result


def run(root,score,labels,n):
    out,p,records=audit(root)
    path=out/"paired.npz"
    z=build(out,labels,p["rows"],records,n) if score else arrays(path)
    refs,seen=validate(out,z,p["rows"])
    report=summarize(z,seen)
    if score:
        with path.open("xb") as f:
            np.savez_compressed(f,**z)
    report.update(code=digest(Path(__file__)),frozen=digest(out/"frozen.json"),references=refs,
        paired=digest(path),primary=p["primary"],contrasts=PRIMARY,seed=1234,bootstrap=10000,
        per_cell=dict(forwards=12,tokens=768),physical_forwards=373*4*12,physical_tokens=373*4*768,
        scope="Raw mIoU is primary. No new fit. C4 indexed heads are transferred unchanged. "
              "Paired 95% pointwise room-name bootstrap. Empty union scores zero. "
              "Interaction = indexed direction contrast minus ordinal direction contrast.")
    for k in REGIONS:
        print(k,report[k]["raw"]["mIoU"],report[k]["raw"]["delta_pp"],flush=True)
    if score:
        save(out/"metrics.json",report)
    else:
        require(compare(report,read(out/"metrics.json")),"Changed factorial estimates")
        print("PASS 134 and 373 controls, regions, exact arm counts, paired room effects")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["score","verify"])
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--labels-root",type=Path,default=LABELS)
    a=p.parse_args()
    require(a.workers>0,"Worker count")
    run(ROOT/("runs" if a.stage=="score" else "results"),a.stage=="score",a.labels_root,a.workers)
