"""Paired evaluation of the storage-only int8 experiment. Verify with NumPy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from round9_verify import arrays, interval, np, replay, weights, valid_hash
from round10_ring_score import histograms, compare
from round11_active import ROOT, REGIONS, digest, read, require
from round11_active_score import PARTS, labels
from round11_link_class import CLASSES
from round11_lite_score import audit as lite_audit, protect

ARMS=["q8_bf10","bf10","fp18"]


def audit(root):
    lite,spec,controls,_=lite_audit(root)
    out=root/"round11/q8"
    p,lock=read(out/"protocol.json"),read(out/"frozen.json")
    names=["round11_q8.py","round11_deploy.py","round11_lite.py"]
    require(p["sources"]=={k:digest(Path(__file__).with_name(k)) for k in names}
            and lock["protocol"]==digest(out/"protocol.json") and p["rows"]==spec["rows"]
            and set(ARMS[1:])<=set(spec["arms"]) and p["windows"]==10
            and p["format"]=="piers-compact-channel-int8-v1" and valid_hash(p["sha256"])
            and p["bootstrap"]==10000 and p["seed"]==1234,"Protocol or cohort changed")
    records={r["key"]:r for r in lock["records"]}
    require(len(records)==len(lock["records"])==266 and set(records)==set(controls)
            and all(valid_hash(r["sha"]) and r["calls"]==10 and r["tokens"]==2560
                    for r in records.values()),"Bad Q8 record")
    info=lock["info"]
    require(valid_hash(info["source_sha256"]) and info["aliases"]>0 and 0<=info["relative_l2"]<1
            and info["quantized_tensors"]<=info["scale_elements"]<=info["quantized_elements"]
            and info["quantized_elements"]<=info["architecture"]["parameters"]
            and info["quantized_elements"]+4*info["scale_elements"]<=p["file_bytes"]
            and info["compact_bytes"]>0,"Invalid Q8 metadata")
    return out,lite,p,records,controls,info


def collect(job):
    root,part,rows,records,controls=job
    gt=labels(root,part,rows)
    h,changes=[],[]
    for r in rows:
        k=r["key"]
        f,l=[root/"round11"/name/(k+".npz") for name in ("q8","lite")]
        require(digest(f)==records[k]["sha"] and digest(l)==controls[k]["sha"],k)
        with np.load(f) as a,np.load(l) as b:
            require(set(a)=={"bf10"},"Bad Q8 arm")
            masks=[a["bf10"],b["bf10"],b["fp18"]]
        y=gt(k)
        require(y.shape==(400 if part=="dense" else 1024,2048)
                and np.all((y<13)|(y==255)),"Native labels "+k)
        h.append(histograms(y,masks))
        changes.append([np.count_nonzero(masks[0]!=m) for m in masks[1:]])
    return np.stack(h),np.asarray(changes,dtype=np.int64)


def build(root,part,rows,records,controls,n):
    jobs=[(root,part,rows[j*len(rows)//n:(j+1)*len(rows)//n],records,controls) for j in range(n)]
    with ProcessPoolExecutor(max_workers=n) as pool:
        h,changes=[np.concatenate(x) for x in zip(*pool.map(collect,jobs))]
    return dict(ids=np.array([r["key"] for r in rows]),groups=np.array([r["group"] for r in rows]),
                arms=np.array(ARMS),regions=np.array(REGIONS),hist=h,changed_400x2048=changes)


def summarize(z,rows):
    h,changes=z["hist"],z["changed_400x2048"]
    n=len(rows)
    require(z["ids"].tolist()==[r["key"] for r in rows] and z["regions"].tolist()==REGIONS
            and z["groups"].tolist()==[r["group"] for r in rows] and z["arms"].tolist()==ARMS
            and h.shape==(n,3,5,169) and h.dtype.kind in "iu" and h.min()>=0
            and np.array_equal(h[:,:,0],h[:,:,1]+h[:,:,3]) and np.all(h[:,:,2]<=h[:,:,1])
            and np.all(h[:,:,4]<=h[:,:,3]) and changes.shape==(n,2) and changes.dtype.kind in "iu"
            and changes.min()>=0 and changes.max()<=400*2048,"Invalid counts")
    bound=1 if rows[0]["part"]=="dense" else 3
    dist=np.abs(h[:,1:,0].astype(np.int64)-h[:,:1,0].astype(np.int64)).sum(2)
    require(np.all(dist<=2*bound*changes),"Invalid change count")
    w=weights(n)
    stats=dict(n=n)
    for j,name in enumerate(REGIONS+["protected"]):
        s=protect(h[:,:,0],w,ARMS) if name=="protected" else replay(h[:,:,j],ARMS,w)
        stats[name]=dict(mIoU={a:float(v[0]) for a,v in s.items()},
            delta_pp={ARMS[0]+"-"+a:interval(s[ARMS[0]]-s[a]) for a in ARMS[1:]})
    rates=100*(w@changes)/(n*400*2048)
    stats["raw_flip"]={ARMS[0]+"-"+a:dict(pct=interval(rates[:,i]),
        pixels=int(changes[:,i].sum()),images=int(np.count_nonzero(changes[:,i])),
        denominator=n*400*2048) for i,a in enumerate(ARMS[1:])}
    cm=h[:,:,0].reshape(n,3,13,13)
    tp=np.diagonal(cm,axis1=2,axis2=3)
    acc=100*(w@tp.sum(2))/(w@cm.sum((2,3)))
    stats["pixel_accuracy_pct"]=dict(zip(ARMS,acc[0].tolist()))
    stats["pixel_accuracy_delta_pp"]={ARMS[0]+"-"+a:interval(acc[:,0]-acc[:,i])
                                      for i,a in enumerate(ARMS[1:],1)}
    iou=100*tp.sum(0)/(cm.sum((0,2))+cm.sum((0,3))-tp.sum(0)).clip(1)
    stats["class_iou_pct"]={a:dict(zip(CLASSES,row.tolist())) for a,row in zip(ARMS,iou)}
    return stats


def run(root,score,workers):
    out,lite,p,records,controls,info=audit(root)
    result=dict(code=digest(Path(__file__)),frozen=digest(out/"frozen.json"),
                controls=digest(lite/"frozen.json"),primary=p["primary"],storage=info,
                file_bytes=p["file_bytes"],sha256=p["sha256"],physical_forwards=2660,
                reduction_vs_compact_pct=100*(1-p["file_bytes"]/info["compact_bytes"]),
                arms=ARMS,seed=1234,bootstrap=10000,
                metrics="Int8 storage, BF16 compute. Native pooled mIoU, empty unions count zero. "
                        "Raw flips at 400x2048. Paired site/image bootstrap, pointwise 95% intervals.")
    for part in PARTS:
        rows=[r for r in p["rows"] if r["part"]==part]
        file=out/(part+"_paired.npz")
        z=build(root,part,rows,records,controls,min(workers,len(rows))) if score else arrays(file)
        s=summarize(z,rows)
        if score:
            with file.open("xb") as f:
                np.savez_compressed(f,**z)
        s["paired"]=digest(file)
        result[part]=s
        print(part,s["full"],s["raw_flip"]["q8_bf10-bf10"],flush=True)
    if score:
        with (out/"metrics.json").open("x") as f:
            json.dump(result,f,allow_nan=False,indent=2)
    else:
        require(compare(result,read(out/"metrics.json")),"Q8 metrics changed")
        print("PASS Q8 storage metadata, cohort, paired counts, flips and intervals")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["score","verify"])
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    require(a.workers>0,"Positive workers required")
    run(ROOT/("runs" if a.stage=="score" else "results"),a.stage=="score",a.workers)
