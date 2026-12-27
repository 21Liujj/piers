"""Exact population enumeration. No measured segmentation scores enter this experiment."""
import argparse
from itertools import product
from round37_i1_sandwich import (ROOT, Path, OUT as PRIOR, TICKS, cut, residual, radii, dispatch,
                                np, read, write, digest, same, check)

OUT=ROOT/"results/round38/i1_counterexample"
POLICIES=["teacher","maximum","same_rank","adjacent"]


def experiment(m=5,l=32):
    area=np.full((41,11),16,dtype=np.int64)
    absent=np.broadcast_to(np.arange(11)<m,(41,11))
    s=np.zeros_like(area)
    s[:l,0]=TICKS
    y=s.copy()
    s[37:,:m]=2*TICKS
    D=residual(s,y,area)
    check(np.all(D[:37]==0) and np.all(D[37:]==2*TICKS),"Population")
    values=np.zeros((41,4),np.int64)
    levels=np.zeros((41,6),np.int64)
    for i in range(41):
        other=np.arange(41)!=i
        lo,hi=radii(D[other])
        bounds=[y,np.maximum(s,y),np.maximum(y,s-hi),np.maximum(y,s-lo)]
        ts=[cut(u[other],area[other],absent[other]) for u in bounds]
        levels[i]=[lo,hi,*ts]
        values[i,0]=int(((y[i]>ts[0])&absent[i]).sum())
        for j,t in enumerate(ts[1:],1):
            decision,_=dispatch(s[i],area[i]>=16,t,hi,11,lambda ix:y[i,ix])
            check(np.array_equal(decision,np.clip(y[i],s[i]-hi,s[i]+hi)>t),"Decision")
            values[i,j]=int((decision&absent[i]).sum())
    return values,levels


def voi():
    # Two possible refined net benefits, probability on the first outcome.
    def gain(a,b,p):
        v=p*a+(1-p)*b
        g=p*max(0,a)+(1-p)*max(0,b)-max(0,v)
        check(abs(g-(p*abs(a)+(1-p)*abs(b)-abs(v))/2)<1e-12 and g>=-1e-12,"VOI")
        return [v,g]
    grid=np.linspace(-1.,1.,9)
    for a,b,p in product(grid,grid,np.linspace(0.,1.,11)):
        gain(a,b,p)
    low=gain(.02,0.,.5)
    high=gain(.8,-.4,.5)
    check(abs(low[0])<abs(high[0]) and low[1]<high[1],"Margin reversal")
    return dict(grid_points=9*9*11,low=low,high=high)


def run(verify):
    values,levels=experiment()
    total=values.sum(0)
    check(total.tolist()==[32,20,52,20] and 5*total[2]>205,"Exact construction")
    check(np.array_equal(levels[0]//TICKS,[0,2,0,1,0,1])
          and np.array_equal(levels[-1]//TICKS,[0,0,1,1,1,1]),"Cutoffs")
    failures=np.zeros(4,np.int64)
    max_excess=np.full(4,-10**9,np.int64)
    for m,l in product(range(1,12),range(38)):
        x,_=experiment(m,l)
        excess=5*x.sum(0)-41*m
        failures+=(excess>0)
        max_excess=np.maximum(max_excess,excess)
    check(failures[2]>0 and not failures[[0,1,3]].any(),"Envelope failure")
    report=dict(design=digest(OUT/"design.json"),code=digest(Path(__file__)),
                parent=digest(PRIOR/"metrics.json"),arms=POLICIES,denominator=205,
                counts=total.tolist(),rates=(total/205).tolist(),alarms_by_image=values.tolist(),
                threshold_order=["q36","q37",*POLICIES],thresholds_ticks=levels.tolist(),
                ticks=TICKS,populations=418,violations=failures.tolist(),
                max_five_times_excess=max_excess.tolist(),voi=voi())
    if verify:
        same(report,read(OUT/"metrics.json"))
    else:
        write(OUT/"metrics.json",report)
    print("PASS",total.tolist(),failures.tolist(),max_excess.tolist(),report["voi"])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=["score","verify"])
    run(ap.parse_args().mode=="verify")
