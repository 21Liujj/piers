"""Held-out ranking diagnostic only. No thresholds are returned for deployment.

On each score tie block advance the negative query cost and positive reward
linearly (one common random retention probability for the entire tie).
Integrate the attainable mean query recall against FPR between 0 and 30%.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from round9_verify import arrays, check, close, digest, interval, read, weights

OUT = Path(__file__).resolve().parents[2]/"results/round10/presence"


def curve(area,h,score,w):
    t,f,n=h.transpose(1,0,2)
    pos=t+n>0
    reward=t/(t+n).clip(1)
    cost=(~pos)&(f>=16)
    free=area<16
    check(not np.any(cost&free),"Free queries cannot incur the declared cost")
    i,j=np.where(~free)
    order=np.argsort(-score[i,j],kind="stable")
    i,j=i[order],j[order]
    start=np.r_[0,1+np.flatnonzero(np.diff(score[i,j]))]
    def group(v):
        values=np.zeros((len(start),len(h)))
        block=np.cumsum(np.isin(np.arange(len(i)),start))-1
        np.add.at(values,(block,i),v[i,j])
        return values.T
    # Preserve vertical (zero cost) segments. The frontier at a stated FPR
    # includes every zero-cost block reachable before the next costly one.
    gain,fp=group(reward),group(cost.astype(float))
    base=(reward*free).sum(1)
    p=pos.sum(1)
    m=(~pos).sum(1)
    ans=[]
    for a in range(0,len(w),256):
        z=w[a:a+256]
        G=z@gain
        F=z@fp
        prev=F.cumsum(1)-F
        baseline=z@base
        den=z@p
        vals=[]
        for alpha in (.20,.30):
            budget=(z@m)*alpha
            remain=budget[:,None]-prev
            q=np.where(F>0,(remain/F.clip(1)).clip(0,1),remain>=0)
            vals.append((baseline+(q*G).sum(1))/den)
            if alpha==.30:
                # Exact integral of each block's linearly increasing
                # acceptance probability from zero to the budget.
                length=np.minimum(F,remain.clip(0))
                integral=(remain-F).clip(0)+.5*length*length/F.clip(1)
                vals.append((baseline+(G*integral).sum(1)/budget)/den)
        ans.append(100*np.stack(vals,axis=1))
    return np.concatenate(ans)


def analyze(profile):
    path=OUT/(profile+".npz")
    z=arrays(path)
    check(len(z["ids"])==len(set(z["ids"]))==100,"Image groups")
    scores={"area":z["area"].astype(float)}
    for k,arm in enumerate(("semantic","joint")):
        p,r=z["predictions"][:,k].transpose(1,0,2)
        p=p.clip(1e-14,1-1e-14)
        lod=np.log(p)-np.log1p(-p)
        scores[arm]=(lod+np.log(r.clip(1e-14))).round(7)
        if k==1:
            scores["presence_only"]=lod.round(7)
    w=weights(100)
    values={k:curve(z["area"],z["h"],s,w) for k,s in scores.items()}
    metrics={"source":digest(path)}
    for col,name in enumerate(("fpr20","fpr30","avg_0_to_30")):
        diff={}
        for a,b in [("joint","semantic"),("joint","presence_only"),("joint","area"),("semantic","area")]:
            diff[a+"-"+b]=interval(values[a][:,col]-values[b][:,col])
        metrics[name]=dict(positive_recall={k:float(v[0,col]) for k,v in values.items()},delta_pp=diff)
    return metrics


def verify(a,b):
    if isinstance(a,dict):
        check(a.keys()==b.keys(),"Keys")
        for k in a:
            verify(a[k],b[k])
    elif isinstance(a,str):
        check(a==b,"Source or scope")
    else:
        close(a,b,"Curve mismatch",tol=1e-7)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["compute","verify"])
    mode=parser.parse_args().mode
    # Toy tie: one true hit and one false positive. R(alpha)=alpha.
    toy=curve(np.array([[20,20]]),np.array([[[20,0],[0,20],[0,0]]]),
              np.ones((1,2)),np.ones((1,1)))
    close(toy,[[20,30,15]],"Linear tie integral")
    result=dict(scope="Post hoc OOF ranking only. Evaluation labels define the curves. "
                "Not a deployed threshold. Folds and scores held fixed, 10,000 paired image draws.",
                code=digest(Path(__file__)))
    for profile in ("sparse","dense"):
        result[profile]=analyze(profile)
        print(profile,result[profile]["avg_0_to_30"],flush=True)
    dest=OUT/"curve.json"
    if mode=="compute":
        with dest.open("x",encoding="utf8") as f:
            json.dump(result,f,indent=2,allow_nan=False)
    else:
        verify(result,read(dest))
        print("PASS OOF operating curves")
