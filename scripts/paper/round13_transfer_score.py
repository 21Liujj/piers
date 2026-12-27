"""Frozen indoor posteriors -> supervised output calibration -> blind predictions -> evaluation.

Run fit, predict, score in this order. Verify refits the small models from archived
calibration samples and recomputes the held-out intervals from image statistics.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from round9_verify import arrays, interval, np, valid_hash, weights
from round10_ring_score import compare
from round13_transfer import (ROOT,RELEASE,ARMS,CLASSES,STAGE1,LORA,manifest,sources,
                              digest,read,require,save,cost,layout)

METHODS=["raw","temperature","bias","affine","balanced","macro"]
ALL=[a+"_"+b for a in ARMS for b in METHODS]
MAIN="c4_index_macro"
PAIRS=[(a+"_macro",a+"_"+m) for a in ARMS for m in METHODS[:-1]]
PAIRS += [("c4_index_"+m,"legacy18_"+m) for m in METHODS]
PAIRS += [(a+"_"+m,a+"_raw") for a in ARMS for m in ("bias","affine","balanced")]
PAIRS += [(MAIN,"legacy18_raw")]
GRID=1024
RIDGE=.002
STEPS=64
LABELS=Path("/root/autodl-tmp/data_extra/SPAN8_PREP")
CODE=Path(__file__)


def split(name):
    f=RELEASE/"training"/("split_"+name+".jsonl")
    return [json.loads(s) for s in f.read_text(encoding="utf8").splitlines() if s.strip()]


def audit(out):
    p,lock=read(out/"protocol.json"),read(out/"frozen.json")
    records={r["key"]:r for r in lock["records"]}
    rows=p["rows"]
    require(rows==manifest() and p["sources"]==sources() and p["arms"]==ARMS
            and p["classes"]==CLASSES and p["seed"]==1234 and p["bootstrap"]==10000
            and p["checkpoint"]==STAGE1 and p["lora"]==LORA
            and p["layouts"]=={a:layout(a) for a in ARMS} and lock["protocol"]==digest(out/"protocol.json")
            and len(records)==len(lock["records"])==477 and set(records)=={r["key"] for r in rows},
            "Unverified posterior protocol")
    c,t=map(sum,zip(*(cost(a) for a in ARMS)))
    require(all(valid_hash(r["sha"]) and (r["calls"],r["tokens"])==(c,t)
                and r["normalized_argmax_changes"]["c4_index"]==0 for r in records.values()),
            "Posterior budget")
    sets={k:{r["id"] for r in split(k)} for k in ("fit","val","calib","heldout")}
    require(list(map(len,sets.values()))==[832,104,104,373]
            and len(set.union(*sets.values()))==1413
            and read(RELEASE/"provenance_check.json")["fit_list_exact_match"],"Non-disjoint IDs")
    fit=read(out/"fit_rgb.json")
    require(set(fit)==sets["fit"] and all(valid_hash(x) for x in fit.values()),"Wrong fit hashes")
    a,b=([r for r in rows if r["part"]==part] for part in ("calib","heldout"))
    rgb={r["rgb"] for r in rows}
    require(len(rgb)==477 and not rgb.intersection(fit.values()) and
            {r["key"] for r in a}==sets["calib"] and {r["key"] for r in b}==sets["heldout"],
            "RGB leak across data splits")
    matched={k for k,r in records.items() if r["matched_prior"]}
    require(not matched if p["prior"] is None else
            digest(out.parent/"indoor/frozen.json")==p["prior"] and
            matched=={r["key"] for r in read(out.parent/"indoor/frozen.json")["records"]},
            "Prior predictions")
    return a,b,records


def sample_index(key):
    # One pixel from each 16x32 block. The same positions are used for both arms.
    rng=np.random.default_rng(int.from_bytes(key.encode(),"little")+1234)
    y,x=np.indices((32,32)).reshape(2,-1)
    return (16*y+rng.integers(0,16,GRID))*1024+32*x+rng.integers(0,32,GRID)


def label(root,meta):
    from PIL import Image
    path=root/meta["area"]/meta["label"]
    require(meta["label"]=="labels/"+meta["id"]+".png","Unsafe label ID")
    with Image.open(path) as f:
        y=np.asarray(f)
    require(y.shape==(512,1024) and y.dtype==np.uint8 and np.all((y<8)|(y==255)),"SPAN8 GT")
    return y.ravel(),digest(path)


def posterior(out,key,rec):
    f=out/(key+".npz")
    require(digest(f)==rec["sha"],"Changed posterior "+key)
    z=arrays(f)
    for arm in ARMS:
        p,h=z[arm],z[arm+"_hard"]
        require(p.shape==(8,512,1024) and p.dtype==np.float32 and np.isfinite(p).all()
                and p.min()>=0 and p.max()<=1 and np.abs(p.sum(0)-1).max()<1e-5
                and h.shape==(512,1024) and h.dtype==np.uint8 and h.max()<8
                and np.count_nonzero(p.argmax(0)!=h)==rec["normalized_argmax_changes"][arm],
                "Corrupt probabilities "+key)
    return z


def encode(p):
    return np.log(p.clip(1e-7,1))


def sample(job):
    out,root,k,meta,rec=job
    z=posterior(out,k,rec)
    ix=sample_index(k)
    x=np.stack([encode(z[a].reshape(8,-1)[:,ix].T) for a in ARMS])
    gt,sha=label(root,meta)
    return np.rint(-x*2048).astype(np.uint16),gt[ix],sha


def logp(z):
    z=z-z.max(1,keepdims=True)
    return z-np.log(np.exp(z).sum(1,keepdims=True))


def design(x):
    return np.column_stack((np.ones(len(x),dtype=x.dtype),(x-x.mean(1,keepdims=True))/4))


def inverse_temp(x,y):
    # The derivative of unweighted NLL is monotone in inverse temperature.
    lo,hi=.25,4.
    target=x[np.arange(len(x)),y].mean()
    for _ in range(24):
        mid=(lo+hi)/2
        if (np.exp(logp(x*mid))*x).sum()/len(x)>target:
            hi=mid
        else:
            lo=mid
    return (lo+hi)/2


def optimize(x,y,beta,mode):
    # Fixed-step Adam on the convex regularized output layer. No validation selection.
    feat=design(x)[:,:1 if mode=="bias" else 9]
    base=x*beta
    w=np.ones(len(x))
    if mode=="balanced":
        w=1/np.bincount(y,minlength=8)[y].astype(float)
    w/=w.sum()
    z=np.zeros((feat.shape[1],8))
    m=v=0.
    ii=np.arange(len(x))
    for j in range(1,STEPS+1):
        d=np.exp(logp(base+feat@z))
        d[ii,y]-=1
        grad=feat.T@(d*w[:,None])+RIDGE*z
        m=.9*m+.1*grad
        v=.99*v+.01*grad*grad
        rate=.035*(1-j/(STEPS+1))
        z-=rate*(m/(1-.9**j))/(np.sqrt(v/(1-.99**j))+1e-8)
    return z-z.mean(1,keepdims=True)


def confusion(y,p):
    return np.bincount(y.astype(np.int64)*8+p,minlength=64).reshape(8,8)


def macro_offset(scores,y):
    # With fixed other scores, assigning class k is a one-dimensional margin test.
    # Recompute the complete eight-class objective for each candidate intercept.
    b=np.zeros(8)
    ii=np.arange(len(y))
    for step in (1.,.5,.25):
        for k in np.argsort(np.bincount(y,minlength=8),kind="stable"):
            alt=scores+b
            alt[:,k]=-np.inf
            runner=alt.argmax(1)
            margin=alt[ii,runner]-scores[:,k]
            best=-np.inf
            for cand in np.clip(b[k]+step*np.array([0,-1,1,-2,2]),-2,2):
                chosen=(cand>margin)|((cand==margin)&(k<runner))
                h=confusion(y,np.where(chosen,k,runner))
                t=h.diagonal()
                score=(t/(h.sum(0)+h.sum(1)-t).clip(1)).mean()-.001*cand**2
                if score>best:
                    best,value=score,cand
            b[k]=value
    return b


def train(z):
    valid=z["y"]<8
    y=z["y"][valid]
    require(len(y)>0 and np.bincount(y,minlength=8).min()>0,"Missing training class")
    result={}
    for i,arm in enumerate(ARMS):
        x=-z["x"][:,i][valid].astype(float)/2048
        beta=inverse_temp(x,y)
        params={m:optimize(x,y,beta,m) for m in ("bias","affine","balanced")}
        b=macro_offset((x*beta+design(x)@params["affine"]).round(5),y)
        result[arm]=dict(beta=beta,macro=b.tolist(),**{k:v.tolist() for k,v in params.items()})
    return result


def fit(out,root,rows,rec,n):
    gt={r["id"]:r for r in split("calib")}
    ids=[r["key"] for r in rows]
    with ProcessPoolExecutor(max_workers=n) as pool:
        x,y,sha=zip(*pool.map(sample,[(out,root,k,gt[k],rec[k]) for k in ids]))
    z=dict(ids=np.array(ids),x=np.stack(x),y=np.stack(y),gt_sha=np.array(sha))
    with (out/"samples.npz").open("xb") as f:
        np.savez_compressed(f,**z)
    print("Calibration classes",np.bincount(z["y"][z["y"]<8]),flush=True)
    params=train(z)
    save(out/"model.json",dict(code=digest(CODE),fit_rgb=digest(out/"fit_rgb.json"),
        posterior=digest(out/"frozen.json"),samples=digest(out/"samples.npz"),methods=METHODS,
        primary="C4 indexed macro vs own unchanged, own NLL affine and calibrated legacy18 macro. "
                "Pooled SPAN8 mIoU. Strictly post-training supervision on 104 calibration images.",
        grid=GRID,steps=STEPS,ridge=RIDGE,params=params))
    print("Calibrated",{a:[p["beta"],p["macro"]] for a,p in params.items()},flush=True)


def model(out,rows,refit=False):
    p=read(out/"model.json")
    require(p["code"]==digest(CODE) and p["fit_rgb"]==digest(out/"fit_rgb.json")
            and p["posterior"]==digest(out/"frozen.json") and p["samples"]==digest(out/"samples.npz")
            and p["methods"]==METHODS and p["steps"]==STEPS and p["grid"]==GRID
            and p["ridge"]==RIDGE,"Changed calibration")
    if refit:
        z=arrays(out/"samples.npz")
        require(z["ids"].tolist()==[r["key"] for r in rows] and z["x"].shape==(104,2,GRID,8)
                and z["y"].shape==(104,GRID) and np.all((z["y"]<8)|(z["y"]==255))
                and z["x"].dtype==np.uint16 and all(valid_hash(x) for x in z["gt_sha"]),"Fit samples")
        for a,params in train(z).items():
            for k,v in params.items():
                np.testing.assert_allclose(v,p["params"][a][k],atol=1e-6,rtol=1e-6)
    return p


def decide(job):
    out,k,rec,params=job
    data=posterior(out,k,rec)
    ix=sample_index(k)
    pred,logs=[],[]
    for a in ARMS:
        p=params[a]
        x=encode(data[a].reshape(8,-1).T.copy())
        base=x*np.float32(p["beta"])
        feat=design(x)
        for name in METHODS:
            if name=="raw":
                pred.append(data[a+"_hard"])
                logits=x
            elif name=="temperature":
                pred.append(data[a+"_hard"])
                logits=base
            else:
                if name=="macro":
                    logits=affine+np.asarray(p[name],np.float32)
                else:
                    w=np.asarray(p[name],np.float32)
                    logits=base+feat[:,:len(w)]@w
                    if name=="affine":
                        affine=logits
                pred.append(logits.argmax(1).astype(np.uint8).reshape(512,1024))
            logs.append(logp(logits[ix]))
    f=out/"decisions"/(k+".npz")
    with f.open("xb") as stream:
        np.savez_compressed(stream,pred=pred,logs=logs)
    return dict(key=k,sha=digest(f))


def predict(out,rows,rec,p,n):
    (out/"decisions").mkdir(exist_ok=False)
    jobs=[(out,r["key"],rec[r["key"]],p["params"]) for r in rows]
    with ProcessPoolExecutor(max_workers=n) as pool:
        records=[]
        for j,v in enumerate(pool.map(decide,jobs)):
            records.append(v)
            if j%25==0:
                print("Blind predictions",j+1,len(rows),flush=True)
    save(out/"decisions.json",dict(model=digest(out/"model.json"),records=records,arms=ALL))


def score_one(job):
    out,root,key,sha,meta=job
    file=out/"decisions"/(key+".npz")
    require(digest(file)==sha,"Changed prediction "+key)
    z=arrays(file)
    y,gt_sha=label(root,meta)
    valid=y!=255
    pred=z["pred"].reshape(len(ALL),-1)
    require(pred.max()<8 and z["logs"].shape==(len(ALL),GRID,8),"Invalid prediction")
    truth=y[valid]
    h=np.stack([confusion(truth,p[valid]) for p in pred])
    sample_gt=y[sample_index(key)]
    idx=np.where(sample_gt!=255)[0]
    loss=-z["logs"][:,idx,sample_gt[idx]].sum(1,dtype=float)
    return h,loss,len(idx),gt_sha


def collect(out,root,rows,decisions,n):
    labels={r["id"]:r for r in split("heldout")}
    ids=[r["key"] for r in rows]
    jobs=[(out,root,k,v["sha"],labels[k]) for k,v in zip(ids,decisions["records"])]
    with ProcessPoolExecutor(max_workers=n) as pool:
        hist,loss,size,gt=zip(*pool.map(score_one,jobs))
    return dict(ids=np.array(ids),groups=np.array([r["group"] for r in rows]),arms=np.array(ALL),
                hist=np.stack(hist),loss=np.stack(loss),size=np.array(size),gt_sha=np.array(gt))


def summarize(z,rows,out):
    h=z["hist"]
    require(z["ids"].tolist()==[r["key"] for r in rows] and z["groups"].tolist()==[r["group"] for r in rows]
            and z["arms"].tolist()==ALL and h.shape==(373,len(ALL),8,8)
            and h.dtype.kind=="i" and h.min()>=0 and np.all(h.sum(3)==h[:,:1].sum(3))
            and z["loss"].shape==(373,len(ALL)) and np.isfinite(z["loss"]).all()
            and z["size"].shape==(373,) and z["size"].min()>=0 and z["size"].max()<=GRID
            and all(valid_hash(x) for x in z["gt_sha"]),"Bad paired ledger")
    old=arrays(RELEASE/"paired_confusions.npz")
    idx=[old["image_ids"].tolist().index(k) for k in z["ids"]]
    require(np.array_equal(h[:,0].sum(2),old["original"][idx].sum(2)),"Native support mismatch")
    for a in ARMS:
        require(np.array_equal(h[:,ALL.index(a+"_raw")],h[:,ALL.index(a+"_temperature")]),"Temperature argmax")
    if read(out/"protocol.json")["prior"] is not None:
        ref=arrays(out.parent/"indoor/paired.npz")
        ix=[z["ids"].tolist().index(k) for k in ref["ids"]]
        require(np.array_equal(ref["gt_sha"],z["gt_sha"][ix]),"Changed SPAN8 labels")
        for a in ARMS:
            require(np.array_equal(h[ix,ALL.index(a+"_raw")],ref["hist"][:,ref["arms"].tolist().index(a),0]),
                    "Prior confusion mismatch "+a)
    rooms,inv=np.unique(z["groups"],return_inverse=True)
    require(len(rooms)==68,"Room groups")
    w=weights(len(rooms))[:,inv]
    def pool(x):
        return (w@x.reshape(len(rows),-1)).reshape(len(w),len(ALL),8)
    t=np.diagonal(h,axis1=2,axis2=3)
    iou=100*pool(t)/pool(h.sum(2)+h.sum(3)-t).clip(1)
    acc=100*(w@t.sum(2))/(w@h.sum((2,3))).clip(1)
    nll=(w@z["loss"])/(w@z["size"])[:,None].clip(1)
    def stats(v):
        return dict(values={a:interval(x) for a,x in zip(ALL,v.T)},
            delta={a+"-"+b:interval(v[:,ALL.index(a)]-v[:,ALL.index(b)]) for a,b in PAIRS})
    return dict(images=len(rows),rooms=len(rooms),mIoU=stats(iou.mean(2)),pixel_accuracy=stats(acc),
        rare_mIoU=stats(iou[:,:,[4,7]].mean(2)),sampled_nll=stats(nll),nll_pixels=int(z["size"].sum()),
        classes={c:stats(iou[:,:,j]) for j,c in enumerate(CLASSES)})


def run(stage,n,root):
    verify=stage=="verify"
    out=ROOT/("results" if verify else "runs")/"round13/transfer"
    calib,test,rec=audit(out)
    if stage=="fit":
        return fit(out,root,calib,rec,n)
    params=model(out,calib,verify)
    if stage=="predict":
        return predict(out,test,rec,params,n)
    decisions=read(out/"decisions.json")
    require(decisions["model"]==digest(out/"model.json") and decisions["arms"]==ALL
            and [r["key"] for r in decisions["records"]]==[r["key"] for r in test]
            and all(valid_hash(r["sha"]) for r in decisions["records"]),"Blind prediction ledger")
    path=out/"paired.npz"
    z=arrays(path) if verify else collect(out,root,test,decisions,n)
    report=summarize(z,test,out)
    if not verify:
        with path.open("xb") as f:
            np.savez_compressed(f,**z)
    report.update(code=digest(CODE),decisions=digest(out/"decisions.json"),paired=digest(path),
                  primary=params["primary"],seed=1234,bootstrap=10000,
                  scope="Supervised calibration. No backbone or LoRA updates. Room-name paired "
                        "percentile intervals conditional on fitted heads. NLL on stratified samples.")
    print("mIoU",report["mIoU"]["values"],flush=True)
    print("Contrasts",report["mIoU"]["delta"],flush=True)
    if verify:
        require(compare(report,read(out/"metrics.json")),"Transfer metrics mismatch")
        print("PASS split hashes, refit, paired counts, room intervals")
    else:
        save(out/"metrics.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["fit","predict","score","verify"])
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--labels-root",type=Path,default=LABELS)
    args=p.parse_args()
    require(args.workers>=1,"Worker count")
    run(args.stage,args.workers,args.labels_root)
