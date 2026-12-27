"""R11 fixed-output, image-held-out mask-quality estimation and triage.

python scripts/paper/round11_i1.py score
python scripts/paper/round11_i1.py verify

Only NumPy and archived counts/features are needed for either operation.
"""
import argparse
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"

import numpy as np
from round11_i1_extract import NAMES,SEM,MARGINAL,MATCH,check,read,digest
from round11_i1_confidence import FIELDS
from round10_presence import fit, sigmoid, RIDGE, predict, threshold
from round10_risk import folds, reference

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"results/round11/i1"
PRIOR=ROOT/"results/round9/i1"
SEED=1234
DRAWS=10000
CAPS=(20,30)
QUALITY=("area","soft_iou","area_model","confidence","geometry","semantic","marginal","rotated","joint")
RISK=("area","soft_iou","confidence","geometry","semantic","rotated","joint")


def load():
    meta=read(OUT/"features.json")
    cf=read(OUT/"confidence.json")
    check(digest(OUT/"features.npz")==meta["features"] and
          digest(OUT/"confidence.npz")==cf["confidence"] and
          meta["code"]==digest(Path(__file__).with_name("round11_i1_extract.py")) and
          cf["code"]==digest(Path(__file__).with_name("round11_i1_confidence.py")) and
          cf["source"]==meta["source"]==digest(PRIOR/"frozen.json"), "R11 inputs changed")
    ids=read(PRIOR/"protocol.json")["ids"]
    with np.load(OUT/"features.npz",allow_pickle=False) as z, \
            np.load(OUT/"confidence.npz",allow_pickle=False) as s:
        check(z["ids"].tolist()==s["ids"].tolist()==meta["ids"]==ids and
              z["profiles"].tolist()==s["profiles"].tolist()==list(NAMES) and
              meta["semantic"]==SEM and meta["marginal"]==MARGINAL and
              meta["match"]==MATCH and cf["fields"]==FIELDS, "Feature layout")
        x,area,conf=z["x"],z["area"].astype(np.int64),s["x"]
        diffs=s["changed_pixels"]
        check(x.shape==(100,2,11,len(SEM)+len(MARGINAL)+2*len(MATCH)) and
              area.shape==(100,2,11) and conf.shape==(100,2,11,len(FIELDS))
              and np.isfinite(x).all() and np.isfinite(conf).all() and
              diffs.sum(0).tolist()==cf["changed_pixels"]
              and np.isin(s["calls"],[19,20]).all() and
              s["calls"].sum(0).tolist()==cf["physical_calls"],"Bad feature values")
        check(np.allclose(np.log1p(area),x[:,:,:,0]) and np.all((area>=16).any(2)),
              "No review proposal on an image or inconsistent support")
    counts=np.stack([reference(PRIOR,p,ids)[:,0] for p in NAMES],axis=1)
    check(np.all(counts[:,:,0]+counts[:,:,1]<=area) and
          np.array_equal(counts[:,0,0]+counts[:,0,2],counts[:,1,0]+counts[:,1,2]),
          "Target mismatch")
    return ids,x,area,conf,counts


def descriptors(x,c):
    s=len(SEM)
    m=s+len(MARGINAL)
    a=m+len(MATCH)
    geom=x[:,:,:s]
    sem=np.concatenate([geom,c],axis=2)
    marginal=np.concatenate([sem,x[:,:,s:m]],axis=2)
    return dict(area_model=geom[:,:,:1],confidence=c,geometry=geom,semantic=sem,marginal=marginal,
                rotated=np.concatenate([marginal,x[:,:,a:]],axis=2),
                joint=np.concatenate([marginal,x[:,:,m:a]],axis=2))


def quality_model(train_x,train_h,test_x):
    center,scale=train_x.mean(0),train_x.std(0).clip(1e-3)
    design=np.column_stack([np.ones(len(train_x)),(train_x-center)/scale])
    y=train_h[:,0]/train_h.sum(1).clip(1)
    coef=fit(design,y)
    q=sigmoid(coef[0]+((test_x-center)/scale)@coef[1:])
    return q,np.r_[center,scale,coef]


def score_oof(x,area,c,h,fold,train_profile,test_profile):
    """Cross-profile runs hold out the same panorama in both profiles."""
    a=area[:,test_profile]
    models={}
    src=descriptors(x[:,train_profile],c[:,train_profile])
    dst=descriptors(x[:,test_profile],c[:,test_profile])
    raw=np.zeros((100,len(QUALITY),11))
    raw[:,0]=a
    raw[:,1]=c[:,test_profile,:,-1]
    for i,name in enumerate(QUALITY[2:],2):
        coefs=[]
        for k in range(5):
            train=(fold[:,None]!=k)&(area[:,train_profile]>=16)
            test=fold==k
            estimates,w=quality_model(src[name][train],h[:,train_profile].transpose(0,2,1)[train],
                                      dst[name][test])
            raw[test,i]=estimates
            coefs.append(w)
        models["coef_"+name]=np.stack(coefs)
    check(np.isfinite(raw).all(),"Invalid quality estimate")
    review=np.where(a[:,None,:]>=16,raw.round(8),np.inf).argmin(2)
    result=dict(raw=raw,review=review,**models)
    if train_profile==test_profile:
        result.update(alarm_gate(src,a,h[:,train_profile],fold))
    return result


def alarm_gate(src,area,counts,fold):
    """Independently calibrate the R10 decision with each choice of evidence."""
    keep=np.zeros((100,len(CAPS),len(RISK),11),bool)
    calibration=np.zeros((5,len(CAPS),len(RISK),3))
    for k in range(5):
        test,tune=fold==k,fold==(k+1)%5
        train=~(test|tune)
        for j,name in enumerate(RISK):
            if name=="area":
                s=area.astype(float)
            elif name=="soft_iou":
                s=src["confidence"][:,:,-1]
            else:
                s=predict(src[name],train,counts[train])[1]
            s=s.round(7)
            for i,cap in enumerate(CAPS):
                record=threshold(s[tune],counts[tune],cap)
                calibration[k,i,j]=record
                keep[test,i,j]=(area[test]<16)|(s[test]>record[0])
    return dict(keep=keep,calibration=calibration)


def ci(v):
    return [float(v[0]),*np.quantile(v[1:],[.025,.975]).tolist()]


def contrast(v,arms):
    return dict(estimate={k:float(z[0]) for k,z in v.items()},
                delta_pp={"joint-"+k:ci(v["joint"]-v[k]) for k in arms
                          if k!="joint" and k in v})


def metrics(area,h,pred,w):
    t,f,n=h.transpose(1,0,2)
    pos=(t+n)>0
    truth=t/(t+f+n).clip(1)
    candidate=area>=16
    small=candidate&(area<=4096)
    count=candidate.sum(1)
    rows=np.arange(len(h))
    def mean(v,mask):
        return (w@(v*mask).sum(1))/(w@mask.sum(1)).clip(1)
    values={}
    def save(group,name,v):
        values.setdefault(group,{})[name]=v*100
    for i,name in enumerate(QUALITY):
        q=pred["raw"][:,i]
        inspect=pred["review"][:,i]
        selected=truth[rows,inspect]
        check(candidate[rows,inspect].all(),"Ineligible review")
        save("reviewed_error",name,w@(1-selected)/len(h))
        save("reviewed_below_50",name,w@(selected<.5)/len(h))
        kept=candidate.copy()
        kept[rows,inspect]=False
        save("retained_iou",name,mean(truth,kept))
        if name=="area":
            continue
        d=q-truth
        save("rmse",name,np.sqrt(mean(d*d,candidate)))
        save("mae",name,mean(np.abs(d),candidate))
        save("small_rmse",name,np.sqrt(mean(d*d,small)))
        cnt=w@candidate
        per_class=np.sqrt((w@(d*d*candidate))/cnt.clip(1))
        save("class_rmse",name,per_class.sum(1)/(cnt>0).sum(1).clip(1))
    result=dict(candidates=int(count.sum()),small=int(small.sum()),
                empty_union_candidates=int((candidate&((t+f+n)==0)).sum()),
                positives=int(pos.sum()),negatives=int((~pos).sum()),
                raw_mean_iou=float(100*truth[candidate].mean()),
                review_count=len(h),quality={k:contrast(v,QUALITY) for k,v in values.items()})
    if "keep" in pred:
        result["alarm"]={}
        for i,cap in enumerate(CAPS):
            q={}
            for j,arm in enumerate(RISK):
                accepted=pred["keep"][:,i,j]
                risk=100*mean(accepted&(f>=16),~pos)
                recall=100*mean(accepted*t/(t+n).clip(1),pos)
                q[arm]=(risk,recall)
            result["alarm"][str(cap)]={label:contrast({k:v[j] for k,v in q.items()},RISK)
                for j,label in enumerate(("negative_fpr","positive_recall"))}
    return result


def same(a,b):
    if isinstance(a,dict):
        check(a.keys()==b.keys(),"Report keys")
        for k in a:
            same(a[k],b[k])
    elif isinstance(a,(list,tuple)) and a and isinstance(a[0],str):
        check(a==b,"Arms")
    elif isinstance(a,str):
        check(a==b,"Digest or scope")
    else:
        np.testing.assert_allclose(a,b,rtol=0,atol=2.e-7)


def write(path,data):
    with path.open("x",encoding="utf8",newline="\n") as f:
        json.dump(data,f,allow_nan=False,indent=2)


def run(verify):
    ids,x,a,c,h=load()
    fold=folds(ids)
    design=read(OUT/"design.json")
    proto=dict(design=digest(OUT/"design.json"),code=digest(Path(__file__)),
        features=digest(OUT/"features.json"),confidence=digest(OUT/"confidence.json"),
        sources={name:digest(Path(__file__).with_name(name+".py")) for name in
                 ("round10_risk","round10_presence","round9_i1")},
        ids=ids,folds=fold.tolist(),arms=list(QUALITY),risk=list(RISK),seed=SEED,
        draws=DRAWS,ridge=RIDGE,primary=design["primary"])
    if not verify:
        write(OUT/"protocol.json",proto)
    check(proto==read(OUT/"protocol.json"),"R11 protocol")
    w=np.vstack([np.ones(100),np.random.default_rng(SEED).multinomial(100,np.full(100,.01),DRAWS)])
    report=dict(protocol=digest(OUT/"protocol.json"),results={})
    for label,src,dst in [("sparse",0,0),("dense",1,1),("dense_to_sparse",1,0)]:
        pred=score_oof(x,a,c,h,fold,src,dst)
        file=OUT/(label+".npz")
        if verify:
            with np.load(file,allow_pickle=False) as z:
                same(pred,dict(z))
        else:
            with file.open("xb") as f:
                np.savez_compressed(f,**pred)
        r=report["results"][label]=metrics(a[:,dst],h[:,dst],pred,w)
        r["predictions"]=digest(file)
        print(label,"RMSE",r["quality"]["rmse"],flush=True)
        print(label,"reviewed_error",r["quality"]["reviewed_error"],flush=True)
    if verify:
        same(report,read(OUT/"metrics.json"))
        print("PASS R11 I1 models, gates, ranks and intervals")
    else:
        write(OUT/"metrics.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["score","verify"])
    run(p.parse_args().stage=="verify")
