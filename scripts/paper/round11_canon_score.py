"""Score canonical origins or replay their integer signatures and paired counts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from round9_verify import arrays, interval, np, replay, weights, valid_hash
from round10_ring_score import compare, histograms
from round11_active import ROOT, REGIONS, digest, read, require, manifest
from round11_active_score import PARTS, labels
from round11_canon import W, SHIFTS, choose, cohort, loss, sample, signature
from round11_orbit_score import verify_design

ARMS=["base","weighted","peak"]
PAIRS=[("weighted","peak"),("weighted","base"),("peak","base")]
AREA=400*W


def protocol(root):
    out=root/"round11/canon"
    p=read(out/"protocol.json")
    lock=read(out/"frozen.json")
    rows=manifest(root/"round10")
    old,refs=verify_design(root/"round11/orbit",root)
    subset=sample(p["rows"])
    rec={r["key"]:r for r in lock["records"]}
    require(p["rows"]==cohort(root) and p["rows"][:180]==old["rows"] and
            len(rec)==len(lock["records"])==len(rows)==266 and
            set(rec)=={r["key"] for r in rows} and p["physical_shift_subset"]==subset and
            p["shifts"]==list(SHIFTS) and p["plan"]==old["layouts"]["ring"] and
            p["bootstrap"]==10000 and p["seed"]==1234 and p["primary"] and
            digest(out/"protocol.json")==lock["protocol"] and
            digest(Path(__file__).with_name("round11_canon.py"))==p["code"],"Protocol mismatch")
    for r,s in zip(rows,p["rows"]):
        key=r["key"]
        x=rec[key]
        require(all(r[k]==s[k] for k in ("key","group","path","rgb","checkpoint"))
                and r["part"]==s["profile"] and x["confirmed"]==list(SHIFTS)
                and valid_hash(x["sha"]) and
                x["calls"]==18*(2+int(r["part"]=="replica")+3*int(key in subset)),
                "Source image, shift or cost changed "+key)
    return p,rows,rec,refs


def collect(args):
    from PIL import Image
    root,part,rows,rec,refs,subset=args
    gt=labels(root,part,rows)
    batch=[]
    for r in rows:
        k=r["key"]
        file=root/"round11/canon"/(k+".npz")
        path=Path(r["path"])
        require(digest(file)==rec[k]["sha"] and digest(path)==r["rgb"],k)
        z=arrays(file)
        sig=z.pop("signature")
        with Image.open(path) as im:
            rgb=np.array(im.convert("RGB"))
        require(rgb.shape==(400,W,3) and np.array_equal(sig,signature(rgb)),"Signature "+k)
        if part!="replica":
            parent=root/"round11/orbit"/(k+".npz")
            require(digest(parent)==refs[k]["sha"] and "base" not in z,"Orbit source "+k)
            with np.load(parent,allow_pickle=False) as ref:
                z["base"]=ref["ring_0"]
        shifted=[a+"_137" for a in ARMS] if k in subset else []
        require(set(z)==set(ARMS+shifted),"Unexpected actions "+k)
        y=gt(k)
        require(y.shape==(400 if part=="dense" else 1024,W) and
                np.all((y==255)|(y<13)),"Label geometry "+k)
        h=histograms(y,[z[a] for a in ARMS+shifted])
        flips=[np.count_nonzero(z[a]!=z[b]) for a,b in zip(ARMS,shifted)]
        batch.append((sig,h[:3],h[3:],flips))
    return batch


def build(root,part,rows,rec,refs,subset,workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        batches=pool.map(collect,[(root,part,rows[i*len(rows)//workers:(i+1)*len(rows)//workers],
                                   rec,refs,subset) for i in range(workers)])
        data=[x for block in batches for x in block]
    keys=[r["key"] for r in rows]
    return dict(ids=np.array(keys),groups=np.array([r["group"] for r in rows]),
                arms=np.array(ARMS),regions=np.array(REGIONS),
                signatures=np.stack([r[0] for r in data]),hist=np.stack([r[1] for r in data]),
                shifted_ids=np.array([k for k in keys if k in subset]),
                shifted_hist=np.stack([r[2] for r in data if len(r[2])]),
                changed=np.asarray([r[3] for r in data if r[3]],dtype=np.int64))


def validate(h,n):
    require(h.shape==(n,3,5,169) and h.dtype.kind in "iu" and h.min()>=0
            and np.array_equal(h[:,:,0],h[:,:,1]+h[:,:,3])
            and np.all(h[:,:,2]<=h[:,:,1]) and np.all(h[:,:,4]<=h[:,:,3]),"Region counts")


def audit(root,part,z,rows,rec,p):
    keys=[r["key"] for r in rows]
    idx=[i for i,k in enumerate(keys) if k in p["physical_shift_subset"]]
    n=len(keys)
    require(z["ids"].tolist()==keys and z["groups"].tolist()==[r["group"] for r in rows]
            and z["arms"].tolist()==ARMS and z["regions"].tolist()==REGIONS and len(idx)==12
            and z["shifted_ids"].tolist()==[keys[i] for i in idx],"Changed pairing")
    h,hs,flip=z["hist"],z["shifted_hist"],z["changed"]
    validate(h,n)
    validate(hs,12)
    diff=(h[idx]!=hs).any(axis=(2,3))
    require(flip.shape==(12,3) and flip.dtype.kind in "iu" and 0<=flip.min()
            and flip.max()<=AREA and not np.any(diff&(flip==0)) and
            np.array_equal(h[idx].reshape(12,3,5,13,13).sum(-1),
                           hs.reshape(12,3,5,13,13).sum(-1)),"Shifted counts or pixel changes")
    parent="canon"
    if part!="replica":
        d=root/"round11/orbit"
        path=d/(part+"_paired.npz")
        old=arrays(path)
        ii=[old["ids"].tolist().index(k) for k in keys]
        parent=digest(path)
        require(parent==read(d/"metrics.json")[part]["sha"]
                and np.array_equal(old["routes"][ii],z["groups"])
                and np.array_equal(h[:,0,:2],old["hist"][ii,old["arms"].tolist().index("ring")]),
                "Full or seam128 orbit replay mismatch")
    s=z["signatures"]
    require(s.dtype==np.int64 and s.shape==(n,W) and 0<=s.min() and
            s.max()<=799*3*255,"Bad signature")
    cost=loss(p["plan"])
    moments=[]
    same=0
    for k,v in zip(keys,s):
        j,m=choose(v,cost)
        require(j==rec[k]["origins"] and m==rec[k]["moment"] and m[1]<=min(m[0],m[2]),
                "Origin or moment mismatch "+k)
        for shift in SHIFTS:
            rot,_=choose(np.roll(v,shift),cost)
            require(rot==[(x+shift)%W for x in j],"Equivariance broken "+k)
        moments.append(m)
        same+=int(j[0]==j[1])
    return idx,parent,np.asarray(moments),same


def contrast(vals):
    return {a+"-"+b:interval(vals[a]-vals[b]) for a,b in PAIRS}


def stability(flip):
    n=len(flip)
    pct=dict(zip(ARMS,(weights(n)@flip*(100/(AREA*n))).T))
    return dict(n=n,pixels=n*AREA,changed_pixels=dict(zip(ARMS,flip.sum(0).tolist())),
                changed_images=dict(zip(ARMS,(flip>0).sum(0).tolist())),
                max_pixels=dict(zip(ARMS,flip.max(0).tolist())),
                pct={a:interval(x) for a,x in pct.items()},delta_pp=contrast(pct))


def summarize(z,idx,parent,m,same):
    n=len(m)
    w=weights(n)
    geometry=dict(zip(ARMS,(w@m/n).T))
    d=dict(n=n,source=parent,same_origin=same,
           moment=dict(mean_sq_px={k:interval(x) for k,x in geometry.items()},
                       delta_sq_px=contrast(geometry)),stability_137=stability(z["changed"]))
    for j,name in enumerate(REGIONS):
        vals=replay(z["hist"][:,:,j],ARMS,w)
        pre,post=[replay(h[:,:,j],ARMS,weights(12)) for h in
                  (z["hist"][idx],z["shifted_hist"])]
        d[name]=dict(mIoU={a:float(v[0]) for a,v in vals.items()},delta_pp=contrast(vals),
                     subset_137_minus_original_pp={a:interval(post[a]-pre[a]) for a in ARMS})
    return d


def run(score,workers):
    root=ROOT/("runs" if score else "results")
    out=root/"round11/canon"
    p,rows,rec,refs=protocol(root)
    report=dict(primary=p["primary"],code=digest(Path(__file__)),frozen=digest(out/"frozen.json"),
                orbit=digest(root/"round11/orbit/frozen.json"),seed=1234,bootstrap=10000,
                physical_forwards=sum(r["calls"] for r in rec.values()),windows_per_policy=18,
                scope="13-class native mIoU. Pointwise paired 95% intervals by image or location. "
                "Stability uses all 400x2048 hard labels after actual 137px replay and unroll. "
                "All cohorts: 137/512/1024px signature checks only outside physical subset.")
    for part in PARTS:
        select=[r for r in rows if r["part"]==part]
        path=out/(part+"_paired.npz")
        z=(build(root,part,select,rec,refs,p["physical_shift_subset"],workers)
           if score else arrays(path))
        args=audit(root,part,z,select,rec,p)
        d=report[part]=summarize(z,*args)
        if score:
            with path.open("xb") as f:
                np.savez_compressed(f,**z)
        d["paired"]=digest(path)
        print(part,"full",d["full"]["mIoU"],d["full"]["delta_pp"],flush=True)
        print(part,"137 px",d["stability_137"]["changed_pixels"],d["stability_137"]["pct"],flush=True)
    if score:
        with (out/"metrics.json").open("x") as f:
            json.dump(report,f,allow_nan=False,indent=2)
    else:
        require(compare(report,read(out/"metrics.json")),"Statistics mismatch")
        print("PASS signatures, origins, orbit controls, physical changes and paired intervals")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["score","verify"])
    parser.add_argument("--workers",type=int,default=4)
    opt=parser.parse_args()
    run(opt.stage=="score",opt.workers)
