"""Post hoc full-mIoU opportunity bounds on the five evaluated 2x proposals.

All optimization uses evaluation counts. This is a diagnostic, never a policy.
Integer counts and rational coefficients are kept exact until JSON reporting.
"""
import argparse
from fractions import Fraction as F
import itertools
from pathlib import Path
import numpy as np

from round11_active import POLICIES, digest, read, require
from round11_active_joint import SRC, OUT, inputs, save


def select(gains,k):
    """Exactly k distinct images, one proposal each. Stable ties by file order."""
    best=gains.argmax(axis=1)
    order=sorted(range(len(gains)),key=lambda i:-gains[i,best[i]])[:k]
    return tuple((i,int(best[i])) for i in order)


def support(gains,k):
    return sum(gains[i,j] for i,j in select(gains,k))


def optimum_ratio(t,u,dt,du,k):
    """Exact class-wise fractional optimum via finite Dinkelbach iterations."""
    r=F(0)
    while True:
        plan=select(dt*r.denominator-du*r.numerator,k)
        s=F(t+sum(dt[i,j] for i,j in plan),u+sum(du[i,j] for i,j in plan))
        if s==r:
            return s
        require(s>r,"Nonmonotone fractional step")
        r=s


def mean_iou(t,u):
    return sum(F(a,b) for a,b in zip(t,u))/len(t)


def update(t,u,dt,du,plan):
    return t+sum(dt[i,j] for i,j in plan),u+sum(du[i,j] for i,j in plan)


def solve(t,u,dt,du,k):
    """A single shared budget. Baseline-centered secants bound the sum of ratios."""
    require(1<=k<=len(dt),"Budget out of range")
    r0=mean_iou(t,u)
    upper=F(0)
    independent=[]
    majorant=np.zeros(dt.shape[:2],dtype=object)
    for c,(a,b) in enumerate(zip(t,u)):
        p,q=dt[:,:,c],du[:,:,c]
        lo,hi=b-support(-q,k),b+support(q,k)
        require(lo>0,"Undefined class IoU")
        independent.append(optimum_ratio(a,b,p,q,k))
        x=b*p-a*q
        left,right=min(0,-support(-x,k)),max(0,support(x,k))
        # For X=sum x, the change in IoU is X/(b U). It is bounded
        # above by max(X/(b lo),X/(b hi)), a convex piecewise line.
        # Its secant on [left,right] is affine in the selected actions.
        if left==right:
            continue
        f1,f2=F(left,b*hi),F(right,b*lo)
        slope=(f2-f1)/(right-left)
        upper+=f1-slope*left
        majorant+=x*slope
    plan=select(majorant,k)
    secant=r0+(upper+support(majorant,k))/len(t)
    free=sum(independent)/len(t)
    # Feasible lower bound from the secant maximizer followed by
    # strictly improving linearized steps. Global optimality isn't assumed.
    v,w=update(t,u,dt,du,plan)
    score=mean_iou(v,w)
    while True:
        grad=sum((dt[:,:,c]*b-du[:,:,c]*a)*F(1,b*b) for c,(a,b) in enumerate(zip(v,w)))
        alt=select(grad,k)
        av,aw=update(t,u,dt,du,alt)
        val=mean_iou(av,aw)
        if val<=score:
            break
        score,v,w,plan=val,av,aw,alt
    require(score<=min(free,secant),"Feasible score exceeds upper bound")
    return score,min(free,secant),free,secant,plan


def exhaustive_check():
    # Include strictly negative optima relative to baseline under an exact quota.
    rng=np.random.default_rng(1234)
    n,m,c=4,3,4
    t=np.array([15,40,15,1],dtype=object)
    u=np.array([25,50,25,2],dtype=object)
    for case in range(8):
        dt=rng.integers(-2,3,size=(n,m,c)).astype(object)
        du=rng.integers(-1,2,size=(n,m,c)).astype(object)
        if case==0:
            dt.fill(-1)
            du.fill(0)
        dt[:,:,-1]=0
        du[:,:,-1]=0
        for k in (1,2,n):
            low,high,free,_,_=solve(t,u,dt,du,k)
            all_scores=[update(t,u,dt,du,tuple(zip(a,b)))
                        for a in itertools.combinations(range(n),k)
                        for b in itertools.product(range(m),repeat=k)]
            truth=max(mean_iou(v,w) for v,w in all_scores)
            separate=sum(max(F(v[i],w[i]) for v,w in all_scores) for i in range(c))/c
            require(low<=truth<=high and free==separate,"Exhaustive oracle mismatch")


def report(data,k):
    h=data["h"][:,:,0].reshape(len(data["ids"]),-1,13,13).astype(object)
    hits=h.diagonal(axis1=2,axis2=3)
    mass=h.sum(2)+h.sum(3)-hits
    t,u=hits[:,0].sum(0),mass[:,0].sum(0)
    dt,du=hits[:,1:]-hits[:,:1],mass[:,1:]-mass[:,:1]
    r=mean_iou(t,u)
    low,high,free,secant,plan=solve(t,u,dt,du,k)
    return dict(k=k,base=float(100*r),feasible_pp=float(100*(low-r)),
                upper_pp=float(100*(high-r)),width_pp=float(100*(high-low)),
                independent_upper_pp=float(100*(free-r)),secant_upper_pp=float(100*(secant-r)),
                oracle_actions={str(data["ids"][i]):POLICIES[j] for i,j in plan})


def run(stage):
    exhaustive_check()
    info=dict(code=digest(Path(__file__)),scope="Post hoc evaluation-label oracle, no deployment. "
              "Full native 13-class mIoU. Exactly K distinct images, one of five 2x actions per image. "
              "Not a confidence interval. Bounds condition on the measured sample and proposals.",
              proposals=POLICIES,exhaustive_toy_cases=24)
    metrics=read(SRC/"metrics.json")
    for part in ("syn","replica","dense"):
        data=inputs(part,True)
        require(metrics[part]["paired"]==data["source"],"Changed paired archive")
        row=dict(source=data["source"])
        for pct in (25,100):
            d=report(data,len(data["ids"])*pct//100)
            require(abs(d["base"]-metrics[part]["full"]["mIoU"]["base"])<1e-9,"Changed base")
            row[str(pct)]=d
            print(part,d["k"],"feasible and upper pp",d["feasible_pp"],d["upper_pp"])
        info[part]=row
    if stage=="score":
        save(OUT/"bounds.json",info)
    else:
        require(read(OUT/"bounds.json")==info,"Oracle discrepancy")
        print("PASS exact rational bounds and exhaustive toy cases")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["score","verify"])
    run(parser.parse_args().stage)
