"""Post hoc: vote over six correlated calibration splits, with risk accounting."""
import argparse
from round13_i1_spatial import (ROOT,Path,np,OUT,SEED,DRAWS,load,read,digest,same,write,check,
                                ci,C,CAPS,ROUTES,dimensions,evaluate,NAMES)

NOMINAL=20
ARM=["dual40","confidence","aligned","centered"]
RULES={"single":(1,NOMINAL),"four":(4,30),"five":(5,24),"all":(6,20)}
COLUMNS=["negative_fpr","positive_recall","mask11","miou13","fp","positive_iou"]


def route(src,j,w,ref):
    base,area,owner,d,c,raw,valid,won,lost,pred,_=dimensions(src,j)
    truth=base.sum(2)
    hits=base.diagonal(axis1=1,axis2=2)
    total=base.sum(1)
    selected=pred["macro"]
    owner,d,c,valid,won,lost=[v[selected] for v in (owner,d,c,valid,won,lost)]
    def count(cls,v):
        return np.bincount(owner*C+cls,weights=v,minlength=100*C).reshape(100,C).astype(np.int64)
    def assess(gate):
        use=gate[owner,d]&gate[owner,c]
        t,s=hits.copy(),total.copy()
        t[:,:C]+=count(c,won*use)-count(d,lost*use)
        s[:,:C]+=count(c,valid*use)-count(d,valid*use)
        check((t>=0).all() and (t<=s).all() and (t<=truth).all() and
              np.array_equal(s.sum(1),total.sum(1)),"Local decision counts")
        return evaluate(t,truth,s,gate,w)
    saved=OUT/(ROUTES[j]+".npz")
    check(ref["arrays"]==digest(saved),"Gate source mismatch")
    with np.load(saved,allow_pickle=False) as z:
        gates=z["gates"][CAPS.index(NOMINAL)]
    neg=truth[:,:C]==0
    eligible=area>=16
    check(gates.shape==(6,len(NAMES),100,11) and not (gates&~eligible).any(),"Shape")
    results,tracks={},{}
    for model in ARM:
        decisions=gates[:,NAMES.index(model)]
        votes=decisions.sum(0)
        for rule,(k,bound) in RULES.items():
            tag=model+"_"+rule
            gate=decisions[0] if rule=="single" else votes>=k
            v,a=assess(gate)
            if rule=="single":
                first=ref["metrics"][str(NOMINAL)]["primary"][model]
                for name in COLUMNS:
                    same(ci(v[name]),first[name])
            else:
                check(bound*k==6*NOMINAL and (a*k<=votes*neg).all(),"Excess alarm bound")
            y=truth[:,:C]
            small=(y>0)&(y<1024)
            detail=dict(alarms=int(a.sum()),multiple=int((a.sum(1)>=2).sum()),
                        positive_accepted=int((gate&~neg).sum()),
                        small_positive_count=int(small.sum()),small_passed=int((small&gate).sum()),
                        alarms_by_class=a.sum(0).tolist(),negative_by_class=neg.sum(0).tolist(),
                        risk_bound_percent=bound,
                        metrics={key:ci(v[key]) for key in COLUMNS})
            results[tag]=detail
            tracks[tag]=v
    pairs=[(m+"_"+r,m+"_single") for m in ARM for r in list(RULES)[1:]]
    pairs+=[("centered_"+r,b+"_"+r) for b in ("confidence","dual40") for r in RULES]
    pairs+=[("centered_all","dual40_single"),("aligned_all","dual40_single")]
    diffs={a+"-"+b:{name:ci(tracks[a][name]-tracks[b][name]) for name in COLUMNS} for a,b in pairs}
    return dict(values=results,contrasts=diffs)


def run(verify):
    ref=read(OUT/"metrics.json")
    check(ref["names"]==NAMES and ref["features"]==digest(OUT/"features.npz"),"Features")
    src=load()
    w=np.vstack([np.ones(100),np.random.default_rng(SEED).multinomial(100,np.full(100,.01),DRAWS)])
    report=dict(code=digest(Path(__file__)),prior=digest(OUT/"metrics.json"),seed=SEED,draws=DRAWS,
                profiles={})
    for j,r in enumerate(ROUTES):
        row=route(src,j,w,ref["profiles"][r])
        report["profiles"][r]=row
        print(r,[(k,v["alarms"],round(v["metrics"]["positive_recall"][0],2))
                 for k,v in row["values"].items() if k.endswith(("_all","_single"))],flush=True)
    if verify:
        same(report,read(OUT/"vote.json"))
        print("PASS all spatial risk votes, original split and image counts")
    else:
        write(OUT/"vote.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["score","verify"])
    run(p.parse_args().stage=="verify")
