"""Post hoc diagnostics for R11 local exchange. No new model or threshold selection.

All eligible boundaries are defined by the original gate and geometric challenger,
without using text votes, model decisions or annotations. The denominator includes
third-class outcomes. Reuse the same posterior pooling with one extra binary
feature: does the challenger have a higher replayed semantic soft IoU?
"""
import argparse
from round11_i1_local import (OUT, Path, check, same, write, read, digest, ci, C, np, load,
                              BUDGETS, SEED, DRAWS, ARMS, POOL, metrics)
from round11_i1 import load as semantic_data

NAMES=("unchanged","majority","text_only","semantic","rotated","joint",
       "semantic_conf","rotated_conf","joint_conf")
PAIRS=(("joint","unchanged"),("joint","text_only"),("joint","semantic"),("joint","rotated"),
       ("joint_conf","semantic_conf"),("joint_conf","rotated_conf"),("joint_conf","unchanged"))


def fit(owner,pair,context,fold,rows):
    score=np.zeros(len(owner),float)
    key=pair*200+context
    for k in range(5):
        test=fold[owner]==k
        a,b=[np.bincount(key[~test],weights=rows[~test,i],minlength=C*C*200).reshape(C*C,200)
             for i in (2,3)]
        prior=(a.sum(0)+1)/((a+b).sum(0)+2)
        theta=(a+POOL*prior)/(a+b+POOL)
        score[test]=theta[pair[test],context[test]]
    return score>.5


def analyze(inputs,conf,model,w):
    p,owner,sig,rows,_,fold,orig,area,keep=inputs
    d,c=np.divmod(sig//(32*25),C)
    pair=d*C+c
    geom=(sig//32)%25
    rot=(sig//2)%4
    real=(sig//8)%4
    stage=conf[owner,c,-1]>conf[owner,d,-1]
    pred=dict(unchanged=np.zeros(len(owner),bool),majority=(sig%2==1),text_only=real==2)
    for name,u in (("semantic",geom),("rotated",geom*4+rot),("joint",geom*4+real)):
        table=model[p+"_"+name]
        pred[name]=table[fold[owner],pair,u]>.5
        same(pred[name],fit(owner,pair,u,fold,rows))
        pred[name+"_conf"]=fit(owner,pair,2*u+stage,fold,rows)
    def total(cls,n):
        return np.bincount(owner*C+cls,weights=n,minlength=C*100).astype(np.int64).reshape(100,C)
    report={}
    for budget in (30,20):
        g=keep[:,BUDGETS.index(budget)]
        active=g[owner,d]&g[owner,c]
        eligible=rows*active[:,None]
        old=model[p+"_"+str(budget)]
        base=old[:,0]
        raw=g*area
        neg=base[:,0]+base[:,2]==0
        alarms=neg&(base[:,1]>=16)
        den=w@total(d,eligible[:,1]).sum(1)
        start=total(d,eligible[:,3]).sum(1)
        check(den.min()>0,"Boundary support")
        results={}
        values={}
        for name in NAMES:
            n,v,a,b=(eligible*pred[name][:,None]).T
            delta=total(c,a)-total(d,b)
            change=total(c,v)-total(d,v)
            h=base+np.stack([delta,change-delta,-delta],axis=1)
            check(h.min()>=0 and np.all(h[:,0]+h[:,1]<=raw+total(c,n)-total(d,n))
                  and np.all((h[:,:2]-base[:,:2]).sum((1,2))==0),"Extended conservation")
            if name in ARMS:
                same(h,old[:,ARMS.index(name)])
            z,_=metrics(h,w,True)
            changed=neg&(h[:,1]>=16)
            z["boundary_accuracy"]=100*(w@(start+delta.sum(1)))/den
            values[name]=z
            results[name]=dict(correct=int((start+delta.sum(1)).sum()),alarms=int(changed.sum()),
                               changed_alarms=int((alarms!=changed).sum()),
                               **{k:float(z[k][0]) for k in ("boundary_accuracy","tp","fp","mask11",
                                  "positive_recall","positive_iou","negative_fpr")})
        diffs={}
        for a,b in PAIRS:
            v,u=values[a],values[b]
            label=a+"-"+b
            diffs[label]={k:ci(v[k]-u[k]) for k in ("boundary_accuracy","tp","mask11",
                                "positive_recall","positive_iou","negative_fpr")}
            diffs[label]["relative_fp_reduction_percent"]=ci(100*(1-v["fp"]/u["fp"]))
        report[str(budget)]=dict(eligible_valid=int(den[0]),arms=results,delta=diffs)
    return report


def run(verify):
    source=read(OUT/"local.json")
    path=OUT/"local_models.npz"
    check(source["models"]==digest(path) and source["source"]==digest(OUT/"local_counts.json")
          and source["code"]==digest(Path(__file__).with_name("round11_i1_local.py")),
          "Local model changed")
    _,_,_,conf,_=semantic_data()
    report=dict(scope="Post hoc diagnostics on the exact original geometric candidate population. "
                "Binary class-mask soft IoU order is not pixel confidence. "
                "Intervals conditional on fitted decisions. Historical development data.",
                original=digest(OUT/"local.json"),semantic=digest(OUT/"confidence.json"),
                code=digest(Path(__file__)),seed=SEED,draws=DRAWS,profiles={})
    w=np.vstack([np.ones(100),np.random.default_rng(SEED).multinomial(100,np.full(100,.01),DRAWS)])
    with np.load(path,allow_pickle=False) as model:
        for j,args in enumerate(load()):
            p=args[0]
            b=report["profiles"][p]=analyze(args,conf[:,j],model,w)
            print(p,b["30"]["delta"]["joint_conf-semantic_conf"]["boundary_accuracy"],flush=True)
    if verify:
        same(report,read(OUT/"local_scope.json"))
        print("PASS local coverage and semantic-confidence diagnostics")
    else:
        write(OUT/"local_scope.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["score","verify"])
    run(parser.parse_args().stage=="verify")
