"""Room-paired SPAN8 evaluation. Predictions for shifted inputs are already unrolled."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from round9_verify import arrays, digest, interval, np, read, valid_hash, weights
from round10_ring_score import check, compare

ROOT=Path(__file__).resolve().parents[2]
ARCHIVE=ROOT/"results/indoor_matched20261112"
LABELS=Path("/root/autodl-tmp/data_extra/SPAN8_PREP/area5/labels")
HISTORY=ARCHIVE/"paired_confusions.npz"
HISTORY_SHA="c40b0d681035d93865adb659d775b914250d27bd6c65e22548b704f807ca21bc"
SPLIT=ARCHIVE/"training/split_heldout.jsonl"
NAMES=["ceiling","chair","door","floor","sofa","table","wall","window"]
ARMS=["legacy18","c2","c4","c4_index","c2_index10"]
SHIFTS=[256,512]
PAIRS=["c4-c2","c4_index-c4","c4_index-legacy18","c4-legacy18","c2-legacy18",
       "c2_index10-legacy18","c2_index10-c4_index","c2_index10-c2"]
IDX=[tuple(ARMS.index(a) for a in key.split("-")) for key in PAIRS]
REGIONS=["full","seam64","interior"]
AREA=np.array([1024,128,896])*512


def audit(out):
    from round13_indoor import cohort,subset,cost,sources,layout,STAGE1,LORA
    p,lock=read(out/"protocol.json"),read(out/"frozen.json")
    rows=p["rows"]
    ids=[r["key"] for r in rows]
    sub=p["subset"]
    rec={r["key"]:r for r in lock["records"]}
    check(p["arms"]==ARMS and p["shifts"]==SHIFTS and rows==cohort(p["limit"])
          and sub==list(subset(rows)) and len(sub)==len(set(sub))>0 and set(sub)<=set(ids)
          and len(ids)==len(rec)==len(lock["records"]) and set(ids)==set(rec)
          and p["classes"]==NAMES and p["checkpoint"]==STAGE1 and p["lora"]==LORA
          and p["layouts"]=={a:layout(a) for a in ARMS}
          and p["sources"]==sources() and lock["protocol"]==digest(out/"protocol.json")
          and p["seed"]==1234 and p["bootstrap"]==10000 and p["primary"],"Changed protocol")
    split=[json.loads(s) for s in SPLIT.read_text(encoding="utf8").splitlines() if s.strip()]
    original={r["id"]:r for r in split}
    check(len(original)==len(split)==373 and set(ids)<=set(original),"Wrong SPAN8 cohort")
    calls,tokens=map(sum,zip(*(cost(a) for a in ARMS)))
    for r in rows:
        key=r["key"]
        old,a=original[key],rec[key]
        runs=3 if key in sub else 1
        check(old["area"]=="area5" and old["fold"]=="heldout" and old["label"]=="labels/"+key+".png"
              and old["width"]==1024 and old["height"]==512 and bool(r["group"])
              and valid_hash(r["rgb"]) and valid_hash(a["sha"]) and a["calls"]==calls*runs
              and a["tokens"]==tokens*runs,key)
    return p,rec


def shard(job):
    from PIL import Image
    out,labels,rows,rec,sub=job
    x=np.arange(1024)
    inside=np.broadcast_to(((x>=64)&(x<960)).astype(np.int16),(512,1024))
    output=[]
    for row in rows:
        k=row["key"]
        path,gt=out/(k+".npz"),labels/(k+".png")
        check(digest(path)==rec[k]["sha"],k)
        maps=arrays(path)
        extra=[f"{a}_{s}" for a in ARMS for s in SHIFTS] if k in sub else []
        check(set(maps)==set(ARMS+extra) and all(m.shape==(512,1024) and m.dtype==np.uint8
              and m.max()<8 for m in maps.values()),"Predicted classes "+k)
        with Image.open(gt) as im:
            y=np.asarray(im)
        check(y.shape==(512,1024) and y.dtype==np.uint8 and np.all((y<8)|(y==255)),"Labels "+k)
        valid=y!=255
        offset=(64*inside+8*y.astype(np.int16))[valid]
        def hist(m):
            a,b=np.bincount(offset+m[valid],minlength=128).reshape(2,8,8)
            return np.stack([a+b,a,b])
        base=np.stack([hist(maps[a]) for a in ARMS])
        rotated=changes=None
        if extra:
            rotated=np.stack([hist(maps[a]) for a in extra]).reshape(5,2,3,8,8)
            diff=np.stack([maps[a]!=maps[f"{a}_{s}"] for a in ARMS for s in SHIFTS]).reshape(5,2,512,1024)
            full=diff.sum((2,3))
            inner=diff[:,:,:,64:960].sum((2,3))
            changes=np.stack([full,full-inner,inner],axis=2)
        output.append((base,rotated,changes,digest(gt)))
    return output


def build(out,labels,p,rec,n):
    rows=p["rows"]
    m=len(rows)
    jobs=[(out,labels,rows[i*m//n:(i+1)*m//n],rec,set(p["subset"])) for i in range(n)]
    with ProcessPoolExecutor(max_workers=n) as pool:
        data=[x for block in pool.map(shard,jobs) for x in block]
    ids=[r["key"] for r in rows]
    indices=[ids.index(k) for k in p["subset"]]
    return dict(ids=np.array(ids),groups=np.array([r["group"] for r in rows]),arms=np.array(ARMS),
                regions=np.array(REGIONS),classes=np.array(NAMES),hist=np.stack([x[0] for x in data]),
                gt_sha=np.array([x[3] for x in data]),shifted_ids=np.array(p["subset"]),
                shifts=np.array(SHIFTS),shifted_hist=np.stack([data[i][1] for i in indices]),
                flipped=np.stack([data[i][2] for i in indices]))


def validate(z,p):
    ids=[r["key"] for r in p["rows"]]
    n,m=len(ids),len(p["subset"])
    h,v,f=z["hist"],z["shifted_hist"],z["flipped"]
    check(z["ids"].tolist()==ids and z["groups"].tolist()==[r["group"] for r in p["rows"]]
          and z["shifted_ids"].tolist()==p["subset"] and z["shifts"].tolist()==SHIFTS
          and z["arms"].tolist()==ARMS and z["classes"].tolist()==NAMES and z["regions"].tolist()==REGIONS
          and len(z["gt_sha"])==n and all(valid_hash(x) for x in z["gt_sha"])
          and h.shape==(n,5,3,8,8) and v.shape==(m,5,2,3,8,8) and f.shape==(m,5,2,3)
          and all(a.dtype.kind=="i" and a.min()>=0 for a in (h,v,f))
          and np.array_equal(h[:,:,0],h[:,:,1]+h[:,:,2]) and np.array_equal(v[:,:,:,0],v[:,:,:,1]+v[:,:,:,2])
          and np.array_equal(f[:,:,:,0],f[:,:,:,1]+f[:,:,:,2]) and np.all(f<=AREA)
          and np.all(h.sum((-1,-2))<=AREA),"Invalid counts")
    check(digest(HISTORY)==HISTORY_SHA,"Changed indoor ledger")
    old=arrays(HISTORY)
    order={k:i for i,k in enumerate(old["image_ids"])}
    prior=old["original"][[order[k] for k in ids]]
    idx=[ids.index(k) for k in p["subset"]]
    check(len(order)==373 and np.all(h.sum(-1)==h[:,:1].sum(-1))
          and np.array_equal(h[:,0,0].sum(-1),prior.sum(-1))
          and np.all(v.sum(-1)==h[idx,:,None].sum(-1))
          and np.all(np.abs(v-h[idx,:,None]).sum((-1,-2))<=2*f),"GT or shift consistency")
    return idx,int(np.count_nonzero(np.any(prior[:,:,:8]!=h[:,0,0],axis=(1,2))))


def room_weights(groups):
    unique,idx=np.unique(groups,return_inverse=True)
    return len(unique),weights(len(unique))[:,idx]


def contrasts(x):
    return {pair:interval(x[:,a]-x[:,b]) for pair,(a,b) in zip(PAIRS,IDX)}


def values(x):
    return {a:interval(v) for a,v in zip(ARMS,x.T)}


def quality(cm,w):
    tp=np.diagonal(cm,axis1=2,axis2=3)
    gt=cm.sum(3)
    unions=gt+cm.sum(2)-tp
    pooled=(w@np.stack([tp,gt,unions],axis=2).reshape(len(cm),-1)).reshape(len(w),5,3,8)
    t,g,u=[pooled[:,:,j] for j in range(3)]
    iou=100*t/u.clip(1)
    macro=iou.mean(2)
    rare=iou[:,:,[4,7]].mean(2)
    acc=100*t.sum(2)/g.sum(2).clip(1)
    return dict(valid_pixels=int(gt[:,0].sum()),support=dict(zip(NAMES,gt[:,0].sum(0).tolist())),
                mIoU=dict(zip(ARMS,macro[0].tolist())),mIoU_interval=values(macro),
                delta_pp=contrasts(macro),rare_mIoU=values(rare),rare_delta_pp=contrasts(rare),
                pixel_accuracy=values(acc),accuracy_delta_pp=contrasts(acc),
                classes={k:dict(iou_pct=values(iou[:,:,i]),delta_pp=contrasts(iou[:,:,i]))
                         for i,k in enumerate(NAMES)}),macro


def summarize(z,p):
    idx,changed=validate(z,p)
    n,w=room_weights(z["groups"])
    m,v=room_weights(z["groups"][idx])
    result=dict(images=len(z["ids"]),rooms=n,shifted_images=len(idx),shifted_rooms=m,
                legacy18_vs_historical_original_different_histograms=changed,rotations={})
    for r,k in enumerate(REGIONS):
        result[k],_=quality(z["hist"][:,:,r],w)
        _,base=quality(z["hist"][idx,:,r],v)
        for j,shift in enumerate(SHIFTS):
            f=100*(v@z["flipped"][:,:,j,r])/(AREA[r]*v.sum(1)[:,None])
            _,rot=quality(z["shifted_hist"][:,:,j,r],v)
            result["rotations"].setdefault(str(shift),{})[k]=dict(
                flipped_pixels=dict(zip(ARMS,z["flipped"][:,:,j,r].sum(0).tolist())),
                pixels=int(AREA[r]*len(idx)),flip_pct=values(f),delta_pp=contrasts(f),
                rotated_minus_original_mIoU_pp=values(rot-base))
    return result


def run(out,labels,score,n):
    p,rec=audit(out)
    file=out/"paired.npz"
    z=build(out,labels,p,rec,min(n,len(p["rows"]))) if score else arrays(file)
    result=summarize(z,p)
    if score:
        with file.open("xb") as f:
            np.savez_compressed(f,**z)
    result.update(code=digest(Path(__file__)),frozen=digest(out/"frozen.json"),paired=digest(file),
        split=digest(SPLIT),historical=HISTORY_SHA,seed=1234,bootstrap=10000,primary=p["primary"],
        physical_forwards=sum(r["calls"] for r in rec.values()),physical_tokens=sum(r["tokens"] for r in rec.values()),
        scope="Room-paired 95% pointwise intervals. Pooled SPAN8 mIoU, empty union counts zero. "
              "Rare sofa/window. Rotation changes include all pixels after inverse rolling.")
    print("Images/rooms",result["images"],result["rooms"],"shifts",result["shifted_images"],result["shifted_rooms"])
    print("Full",result["full"]["mIoU"],result["full"]["delta_pp"]["c4-c2"])
    print("Quarter-turn",result["rotations"]["256"]["full"]["flip_pct"],
          result["rotations"]["256"]["full"]["delta_pp"]["c4-c2"])
    if score:
        with (out/"metrics.json").open("x") as f:
            json.dump(result,f,allow_nan=False,indent=2)
    else:
        check(compare(result,read(out/"metrics.json")),"Changed room-paired intervals")
        print("PASS SPAN8 cohort, label masses, regions, shifts and room resampling")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["score","verify"])
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--labels",type=Path,default=LABELS)
    a=p.parse_args()
    check(a.workers>0,"Worker count")
    run(ROOT/("runs" if a.stage=="score" else "results")/"round13/indoor",a.labels,a.stage=="score",a.workers)
