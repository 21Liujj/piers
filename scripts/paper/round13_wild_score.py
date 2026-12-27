"""Score WildPASS shared classes after the 400-image RGB-deduplicated run freezes.

Keep the full 13-channel argmax. On annotated pixels, predictions outside the
four groups are errors. No conditional renormalization or filtering by predictions.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile
from round9_verify import arrays, digest, interval, np, read, valid_hash, weights
from round10_ring_score import check, compare

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/"configs/piers/paper20261109/datasets"
LEGACY=ROOT/"results/paper20261109/wildpass8_histograms.npz"
LEGACY_SHA="ec54df16cf88aff85a5819d21a350c1e0764f86c195f1d62a9f6ee69b14d7a02"
Q8="862176703aed6d0e033eb1e0d372a800c8ff4fc205c304e793a20af23c0f6c9e"
ARMS=["fp18","ring10","orbit10","index10","index14"]
PRIMARY=["index10-orbit10","index10-fp18"]
PAIRS=PRIMARY+["index10-ring10","orbit10-ring10","ring10-fp18","orbit10-fp18",
               "index14-index10","index14-fp18","index14-ring10"]
IDX=[tuple(ARMS.index(k) for k in pair.split("-")) for pair in PAIRS]
REGIONS=["full","seam128","interior"]
CLASSES=["road","sidewalk","person","vehicle"]
CHANNELS=[0,1,11,12]
RAW=[0,11,12,13,24,4,17,5,8]  # ignored background, then historical eight
TARGET={11:0,12:1,17:2,4:3,5:3,8:3}
AREA=np.array([2048,256,1792])*400


def audit(out):
    from round13_wild import manifest,sources
    p,lock=read(out/"protocol.json"),read(out/"frozen.json")
    rows=p["rows"]
    check(lock["protocol"]==digest(out/"protocol.json") and rows==manifest()
          and p["arms"]==ARMS and p["sources"]==sources() and p["sha256"]==Q8
          and p["seed"]==1234 and p["bootstrap"]==10000 and p["primary"],"Changed protocol")
    d=read(CONFIG/"densepass_samples.json")["samples"]
    w=read(CONFIG/"wildpass_samples.json")["samples"]
    dense={r["canonical_pixel_sha256"] for r in d}
    wild={r["canonical_pixel_sha256"] for r in w}
    keep={r["image_id"]:r for r in w if r["canonical_pixel_sha256"] not in dense}
    check(len(wild)==len(w)==500 and len(dense)==len(d)==len(wild&dense)==100
          and len(rows)==len(keep)==400 and {r["key"] for r in rows}==set(keep),"Overlap exclusion")
    rec={r["key"]:r for r in lock["records"]}
    baseline=read(out/"baseline.json")
    fp={r["key"]:r for r in baseline}
    checkpoint=read(CONFIG.parent/"memory.json")["checkpoint_sha256"]
    check(len(rec)==len(lock["records"])==len(fp)==len(baseline)==400 and set(rec)==set(fp)==set(keep)
          and digest(out/"baseline.json")==lock["baseline"],"Incomplete predictions")
    for r in rows:
        k=r["key"]
        v,a=keep[k],rec[k]
        check(v["source"]["path"]==f"WildPASS13/images/{r['id']}.png"
              and v["GT"]["path"]==f"WildPASS/gtFine/val/cs/{r['id']}.png"
              and v["original_size"]==[2048,400] and v["source_sha256"]==r["rgb"]
              and v["canonical_pixel_sha256"]==r["pixels"] and v["GT_sha256"]==r["gt"]
              and valid_hash(a["ref"]) and a["ref"]==fp[k]["sha"] and fp[k]["checkpoint"]==checkpoint
              and valid_hash(a["sha"]) and a["calls"]==62 and a["tokens"]==22272,k)
    return p,rec


def shard(job):
    from PIL import Image
    out,gt_dir,rows,rec=job
    lut=np.full(256,-1,dtype=np.int16)
    for raw,t in TARGET.items():
        lut[raw]=t
    band=np.broadcast_to(((np.arange(2048)>=128)&(np.arange(2048)<1920)).astype(np.int16),(400,2048))
    hist,support,flips=[],[],[]
    for row in rows:
        k=row["key"]
        pred=out/(k+".npz")
        gt=gt_dir/(str(row["id"])+".png")
        check(digest(pred)==rec[k]["sha"] and digest(gt)==row["gt"],"Changed input "+k)
        with ZipFile(pred) as archive:
            check(sha256(archive.read("fp18.npy")).hexdigest()==rec[k]["ref"],"Changed FP18 "+k)
        maps=arrays(pred)
        check(set(maps)==set(ARMS) and all(m.shape==(400,2048) and m.dtype==np.uint8
              and m.max()<13 for m in maps.values()),"Shape or channels "+k)
        with Image.open(gt) as im:
            y=np.asarray(im)
        check(y.shape==(400,2048) and y.dtype==np.uint8,"Raw labels "+k)
        raw=np.bincount((256*band+y).ravel(),minlength=512).reshape(2,256)[:,RAW]
        check(raw.sum()==y.size,"Unknown raw label "+k)
        support.append(raw)
        t=lut[y]
        valid=t>=0
        offset=(52*band+13*t)[valid]
        labels=[maps[a][valid] for a in ARMS]
        hist.append([np.bincount(offset+m,minlength=104).reshape(2,4,13) for m in labels])
        truth=np.asarray(CHANNELS)[t[valid]]
        right=[m==truth for m in labels]
        flips.append([[np.count_nonzero(labels[a]!=labels[b]),np.count_nonzero(right[a]&~right[b]),
                       np.count_nonzero(right[b]&~right[a])] for a,b in IDX])
    return np.asarray(hist),np.asarray(support),np.asarray(flips)


def build(out,gt_dir,rows,rec,n):
    jobs=[(out,gt_dir,rows[i*400//n:(i+1)*400//n],rec) for i in range(n)]
    with ProcessPoolExecutor(max_workers=n) as pool:
        h,r,flip=[np.concatenate(v) for v in zip(*pool.map(shard,jobs))]
    return dict(ids=np.array([r["key"] for r in rows]),arms=np.array(ARMS),regions=np.array(REGIONS),
        raw_ids=np.array(RAW),classes=np.array(CLASSES),channels=np.array(CHANNELS),
        pairs=np.array(PAIRS),hist=np.concatenate([h.sum(2,keepdims=True),h],axis=2),
        raw=np.concatenate([r.sum(1,keepdims=True),r],axis=1),changes=flip)


def validate(z,rows):
    h,r,flip=z["hist"],z["raw"],z["changes"]
    check(z["ids"].tolist()==[row["key"] for row in rows] and z["arms"].tolist()==ARMS
          and z["regions"].tolist()==REGIONS and z["classes"].tolist()==CLASSES
          and z["channels"].tolist()==CHANNELS and z["pairs"].tolist()==PAIRS
          and z["raw_ids"].tolist()==RAW and r.shape==(400,3,9) and h.shape==(400,5,3,4,13)
          and flip.shape==(400,len(PAIRS),3) and all(v.dtype.kind=="i" and v.min()>=0 for v in (h,r,flip))
          and np.array_equal(h[:,:,0],h[:,:,1]+h[:,:,2]) and np.array_equal(r[:,0],r[:,1]+r[:,2])
          and np.all(r.sum(-1)==AREA),"Invalid archive")
    check(digest(LEGACY)==LEGACY_SHA,"Changed native eight-class archive")
    old=arrays(LEGACY)
    order={k:i for i,k in enumerate(old["image_ids"])}
    ix=[order[k] for k in z["ids"]]
    check(len(order)==500 and all(np.array_equal(old[m][ix].sum(-1),r[:,0,1:])
          for m in ("original","full")),"Native GT row masses do not match the historical ledger")
    support=np.stack([r[:,:,1],r[:,:,2],r[:,:,6],r[:,:,5]+r[:,:,7]+r[:,:,8]],axis=-1)
    check(np.all(h.sum(-1)==support[:,None]) and np.all(support[:,0].sum(-1)>0),
          "Wrong label mapping or valid pixels")
    hits=h[:,:,0,np.arange(4),CHANNELS].sum(-1)
    for i,(a,b) in enumerate(IDX):
        changed,fix,broken=flip[:,i].T
        check(np.all(changed<=support[:,0].sum(-1)) and np.all(fix+broken<=changed)
              and np.array_equal(hits[:,a]-hits[:,b],fix-broken)
              and np.all(np.abs(h[:,a,0]-h[:,b,0]).sum((1,2))<=2*changed),"Change audit")


def contrast(x):
    return {key:interval(x[:,a]-x[:,b]) for key,(a,b) in zip(PAIRS,IDX)}


def region(h,raw,area,w):
    # Keep all thirteen prediction columns. Only GT rows belong to four classes.
    tp=h[:,:,np.arange(4),CHANNELS]
    truth=h.sum(-1)
    union=truth+h.sum(2)[:,:,CHANNELS]-tp
    miss=h[:,:,:,2:11].sum(-1)
    pooled=(w@np.stack([tp,truth,union,miss],axis=2).reshape(400,-1)).reshape(len(w),5,4,4)
    t,g,u,m=[pooled[:,:,i] for i in range(4)]
    iou=100*t/u.clip(1)
    acc=100*t.sum(-1)/g.sum(-1).clip(1)
    inactive=100*m.sum(-1)/g.sum(-1).clip(1)
    score=iou.mean(2)
    nvalid=truth[:,0].sum(1)
    eligible=100*(w@nvalid)/(400*area)
    return dict(valid_pixels=int(nvalid.sum()),all_pixels=int(400*area),eligibility_pct=interval(eligible),
        eligible_images=int((nvalid>0).sum()),ignored_raw0=int(raw[:,0].sum()),
        ignored_curb_crosswalk=int(raw[:,3:5].sum()),support=dict(zip(CLASSES,g[0,0].astype(int).tolist())),
        mIoU=dict(zip(ARMS,score[0].tolist())),mIoU_interval={a:interval(x) for a,x in zip(ARMS,score.T)},
        delta_pp=contrast(score),pixel_accuracy_pct={a:interval(x) for a,x in zip(ARMS,acc.T)},
        pixel_accuracy_delta_pp=contrast(acc),inactive_errors=dict(zip(ARMS,miss.sum((0,2)).tolist())),
        inactive_pct={a:interval(x) for a,x in zip(ARMS,inactive.T)},inactive_delta_pp=contrast(inactive),
        classes={c:dict(iou_pct={a:interval(x) for a,x in zip(ARMS,iou[:,:,j].T)},
                   delta_pp=contrast(iou[:,:,j]),inactive_errors=dict(zip(ARMS,miss[:,:,j].sum(0).tolist())))
                 for j,c in enumerate(CLASSES)})


def summarize(z):
    w=weights(400)
    h=z["hist"]
    stats={k:region(h[:,:,i],z["raw"][:,i],AREA[i],w) for i,k in enumerate(REGIONS)}
    valid=w@h[:,0,0].sum((1,2))
    stats["valid_changes"]={}
    for j,k in enumerate(PAIRS):
        changed,fix,broken=(w@z["changes"][:,j]).T
        stats["valid_changes"][k]=dict(flip_pct=interval(100*changed/valid),
            corrected=int(fix[0]),broken=int(broken[0]),other=int(changed[0]-fix[0]-broken[0]))
    return stats


def run(out,score,workers,gt_dir):
    p,rec=audit(out)
    file=out/"paired.npz"
    z=build(out,gt_dir,p["rows"],rec,workers) if score else arrays(file)
    validate(z,p["rows"])
    result=summarize(z)
    if score:
        with file.open("xb") as f:
            np.savez_compressed(f,**z)
    result.update(code=digest(Path(__file__)),frozen=digest(out/"frozen.json"),paired=digest(file),
        history=LEGACY_SHA,q8=Q8,arms=ARMS,primary=p["primary"],contrasts=PRIMARY,n=400,
        physical_forwards=400*62,physical_tokens=400*22272,bootstrap=10000,seed=1234,
        scope="Four-class pooled IoU on raw 11,12,17,4/5/8. Other predictions count as misses. "
              "Ignore raw 0,13,24 only. Image-paired pointwise 95% bootstrap intervals. "
              "Historical WildPASS development set after excluding 100 RGB duplicates.")
    for name in REGIONS:
        print(name,result[name]["mIoU"],"valid",result[name]["valid_pixels"],flush=True)
        for pair in PRIMARY:
            print(pair,result[name]["delta_pp"][pair],flush=True)
    if score:
        with (out/"metrics.json").open("x") as f:
            json.dump(result,f,allow_nan=False,indent=2)
    else:
        check(compare(result,read(out/"metrics.json")),"Changed results")
        print("PASS WildPASS cohort, native eligibility, regions, classes, errors and intervals")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["score","verify"])
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--gt-dir",type=Path,default=ROOT.parent/"data/WildPASS/gtFine/val/cs")
    a=p.parse_args()
    check(1<=a.workers<=400,"Worker count")
    run(ROOT/("runs" if a.stage=="score" else "results")/"round13/wild",
        a.stage=="score",a.workers,a.gt_dir)
