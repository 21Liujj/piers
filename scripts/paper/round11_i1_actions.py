"""Train nested, query-level shrinkage rules under the R10 frozen acceptance gate.

python scripts/paper/round11_i1_actions.py audit [--archive path/to/R9_predictions.tar.gz]
python scripts/paper/round11_i1_actions.py score
python scripts/paper/round11_i1_actions.py verify
"""
import argparse
from hashlib import sha256
import io
import tarfile
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"

import numpy as np
from round11_i1 import (OUT, ROOT, PRIOR, NAMES, read, digest, check, folds, RIDGE, DRAWS, SEED,
                        Path, write, same, sigmoid, fit, descriptors, load, ci)
from round10_risk import ARMS as OLD, NAMES as POLICIES, BUDGETS, decisions, reference
from round10_presence import ARCHIVE
from round9_i1 import metrics

RISK = ROOT/"results/round10/risk"
CHOICES = ("projection_limited","intersection","support_projection")
ARMS = ("no_change","intersection","support","semantic","action_geometry","rotated","joint","oracle")
MODELS = ("semantic","action_geometry","rotated","joint")


def audit(archive):
    lock=read(PRIOR/"frozen.json")
    ids=read(PRIOR/"protocol.json")["ids"]
    expected={"i1/"+p+"/"+r["key"]+".npz":(p,r["key"],r["sha"])
              for p in NAMES for r in lock["records"][p]}
    areas={}
    lut=np.array([i.bit_count() for i in range(256)],np.uint8)
    with tarfile.open(archive,"r|gz") as tar:
        for m in tar:
            if m.name not in expected:
                continue
            p,key,h=expected[m.name]
            check(m.isfile() and (p,key) not in areas,"Duplicate or invalid member")
            b=tar.extractfile(m).read()
            check(sha256(b).hexdigest()==h,"Changed archived prediction")
            with np.load(io.BytesIO(b),allow_pickle=False) as z:
                pred=np.stack([z[c] for c in CHOICES])
            check(pred.shape==(3,11,400,256) and pred.dtype==np.uint8,"Prediction layout")
            check(not np.any(pred[1:]&~pred[:1]),"A proposed mask exceeds its parent")
            check(not np.any(pred[1]&~pred[2]),"Intersection not contained in support")
            areas[p,key]=lut[pred].sum((2,3))
    check(len(areas)==len(expected)==200,"Incomplete mask archive")
    gates={}
    for p in NAMES:
        path=RISK/(p+"_gates.npz")
        with np.load(path,allow_pickle=False) as z:
            check(z["ids"].tolist()==ids and
                  np.array_equal(z["area"][:,[OLD.index(k) for k in CHOICES]],
                                 np.stack([areas[p,k] for k in ids])),"R10 area mismatch")
        gates[p]=digest(path)
    write(OUT/"subsets.json",dict(samples=200,profile_queries=2200,archive=digest(archive),
            masks=digest(PRIOR/"frozen.json"),gates=gates,choices=list(CHOICES),
            relation="intersection subset of support_projection subset of projection_limited",
            checked="All original 400x2048 packed masks. Area and byte-identical file checks.",
            code=digest(Path(__file__))))


def precedence(x,d):
    """Cost-sensitive logistic loss for sign. Zero-change examples have zero preference weight."""
    weight=np.abs(d)
    weight/=weight.mean()
    sign=(d>0).astype(float)
    reg=np.diag([0.]+[RIDGE]*(x.shape[1]-1))
    v=np.zeros(x.shape[1])
    def objective(z):
        logit=x@z
        return (weight*(np.logaddexp(0.,logit)-sign*logit)).sum()+.5*z@reg@z
    for _ in range(60):
        p=sigmoid(x@v)
        grad=x.T@(weight*(p-sign))+reg@v
        if np.max(np.abs(grad))<1.e-6:
            return v
        h=x.T@((weight*p*(1-p))[:,None]*x)+reg
        step=np.linalg.solve(h,grad)
        for _ in range(40):
            if objective(v-step)<=objective(v)-.0001*grad@step:
                break
            step*=.5
        v-=step
    raise ValueError("Preference model did not converge")


def train(train_x,train_d,test_x):
    mu,scale=train_x.mean(0),train_x.std(0).clip(.001)
    x=np.column_stack([np.ones(len(train_x)),(train_x-mu)/scale])
    check(train_d.min()<0<train_d.max() and np.max(abs(train_d))<=1,"Bad gain targets")
    pref=precedence(x,train_d)
    mag=fit(x,abs(train_d))
    z=(test_x-mu)/scale
    p=sigmoid(pref[0]+z@pref[1:])
    m=sigmoid(mag[0]+z@mag[1:])
    return np.stack([p,m],-1),np.r_[mu,scale,pref,mag]


def inputs(p,ids,fold,h):
    path=RISK/(p+"_gates.npz")
    subset=read(OUT/"subsets.json")
    baseline=read(RISK/"frozen.json")
    check(subset["masks"]==digest(PRIOR/"frozen.json") and subset["code"]==digest(Path(__file__))
          and subset["gates"][p]==digest(path)==baseline["records"][p]["gates"]
          and subset["choices"]==list(CHOICES),"Subset or gate audit mismatch")
    with np.load(path,allow_pickle=False) as z:
        area=z["area"]
        check(z["ids"].tolist()==ids and np.array_equal(fold,z["fold"]),"R10 IDs or folds")
        keep,cal=decisions(area,h,fold)
        check(np.array_equal(keep,z["keep"]) and np.array_equal(cal,z["calibration"]),"R10 gate mismatch")
    ix=[OLD.index(k) for k in CHOICES]
    h,area=h[:,ix],area[:,ix]
    check(np.all(h[:,1:,:2]<=h[:,:1,:2]) and np.all(area[:,1:]<=area[:,:1]),"Non-nested counts")
    return area,h,keep[:,:,POLICIES.index("projected")]


def policy(x,c,area,h,fold):
    features=descriptors(x,c)
    target=h[:,:,0]/h.sum(2).clip(1)
    dif=target[:,1:]-target[:,:1]
    parent=area[:,:1]
    sub=area[:,1:]
    eligible=(sub>0)&(sub<parent)
    retain=sub/parent.clip(1)
    aux=np.stack([np.log1p(parent+np.zeros_like(sub)),np.log1p(sub),retain,
                  retain**2,np.log1p(parent-sub)],-1)
    kind=np.broadcast_to(np.array([0.,1.])[None,:,None,None],(100,2,11,1))
    def select(score):
        values=np.where(eligible,score,-np.inf)
        return np.concatenate([np.zeros((100,1,11)),values],1).argmax(1).astype(np.uint8)
    actions={k:np.full((100,11),i,np.uint8) for i,k in enumerate(ARMS[:3])}
    outputs={}
    for arm in MODELS:
        z=features["semantic" if arm=="action_geometry" else arm]
        components=[np.repeat(z[:,None],2,axis=1),kind]
        if arm!="semantic":
            components.append(aux)
        cov=np.concatenate(components,-1)
        result=np.zeros((100,2,11,2))
        coef=[]
        for k in range(5):
            fit_mask=(fold[:,None,None]!=k)&eligible
            test=fold==k
            result[test],w=train(cov[fit_mask],dif[fit_mask],cov[test])
            coef.append(w)
        p,m=result.transpose(3,0,1,2)
        actions[arm]=select(((2*p-1)*m).round(9))
        outputs[arm+"_scores"]=result
        outputs[arm+"_folds"]=np.stack(coef)
    # Upper bound for the stated actions only. Never provided to a predictor.
    actions["oracle"]=select(dif)
    outputs["action"]=np.stack([actions[k] for k in ARMS],axis=1)
    return outputs


def summarize(action,h,gate,w):
    parent=h[:,0]
    alternatives={}
    draws={}
    for i,arm in enumerate(ARMS):
        pick=action[:,i]
        a=np.take_along_axis(h,pick[:,None,None,:],axis=1)[:,0].copy()
        a[:,2]+=a[:,0]*~gate
        a[:,:2]*=gate[:,None]
        check(np.all(a[:,:2]<=parent[:,:2]*gate[:,None]),"New positives introduced")
        v,more=metrics(a,w,True)
        draws[arm]=v
        counts=np.bincount(pick[gate],minlength=3)
        alternatives[arm]=dict(**{k:float(z[0]) for k,z in v.items()},
                           choices=counts.tolist(),negative_alarms=more["negative_fp16"])
    sizes=("mask11","positive_iou","positive_recall","negative_fpr","fp","precision","recall")
    diffs={}
    for src in ("joint","action_geometry","semantic","oracle"):
        for dst in ARMS:
            if src==dst or dst=="oracle":
                continue
            diffs[src+"-"+dst]={k:ci(draws[src][k]-draws[dst][k]) for k in sizes}
    return dict(arms=alternatives,delta=diffs)


def run(verify):
    ids,x,_,c,_=load()
    fold=folds(ids)
    w=np.vstack([np.ones(100),np.random.default_rng(SEED).multinomial(100,np.full(100,.01),DRAWS)])
    report=dict(code=digest(Path(__file__)),inputs=digest(OUT/"protocol.json"),
        design=digest(OUT/"action_design.json"),audit=digest(OUT/"subsets.json"),
        arms=list(ARMS),seed=SEED,bootstrap=DRAWS,order=list(CHOICES),profiles={})
    for j,p in enumerate(NAMES):
        area,h,keep=inputs(p,ids,fold,reference(PRIOR,p,ids))
        policy_output=policy(x[:,j],c[:,j],area,h,fold)
        dest=OUT/(p+"_action.npz")
        if verify:
            with np.load(dest,allow_pickle=False) as z:
                same(policy_output,dict(z))
        else:
            with dest.open("xb") as stream:
                np.savez_compressed(stream,**policy_output)
        result=report["profiles"][p]=dict(predictions=digest(dest))
        for budget in (30,20):
            b=keep[:,BUDGETS.index(budget)]
            block=result[str(budget)]=summarize(policy_output["action"],h,b,w)
            print(p,budget,"joint - no change",block["delta"]["joint-no_change"]["positive_iou"],
                  "joint - geometry",block["delta"]["joint-action_geometry"]["positive_iou"],flush=True)
    if verify:
        same(report,read(OUT/"actions.json"))
        print("PASS R11 I1 subset actions, calibration, counts, intervals")
    else:
        write(OUT/"actions.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["audit","score","verify"])
    parser.add_argument("--archive",type=Path,default=ARCHIVE)
    opt=parser.parse_args()
    if opt.stage=="audit":
        audit(opt.archive)
    else:
        run(opt.stage=="verify")
