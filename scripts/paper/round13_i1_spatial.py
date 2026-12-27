"""Cross-fitted query gates with spatial semantic/text agreement and a cyclic null."""
import argparse
from itertools import combinations
from round13_i1 import (ROOT, Path, np, load, read, digest, same, check, write, ci, SEED, DRAWS,
      ROUTES, CAPS, C, PREVIOUS, OUT as PRIOR, GATES, predict, calibrate, dimensions, evaluate)
from round13_i1_spatial_extract import SEM, TEXT

OUT=ROOT/"results/round13/spatial"
NAMES=["dual40","confidence","text_size","rotated","aligned","centered"]
STATS=["negative_fpr","positive_recall","mask11","miou13","fp","positive_iou"]
SPLITS=list(combinations(range(1,5),2))


def features(ids,areas):
    with np.load(OUT/"features.npz",allow_pickle=False) as f, \
            np.load(PREVIOUS/"counts.npz",allow_pickle=False) as r:
        x=f["features"].astype(np.float64)
        check(f["ids"].tolist()==list(ids) and np.array_equal(f["hashes"],r["hashes"][:,0])
              and np.array_equal(f["area"].reshape(300,C),areas)
              and f["code"].item()==digest(Path(__file__).with_name("round13_i1_spatial_extract.py"))
              and f["streams"].item()==read(PREVIOUS/"counts.json")["streams"]
              and x.shape==(3,100,C,len(SEM)+2*len(TEXT)) and np.isfinite(x).all()
              and np.array_equal(x[:,:,:,9:11],x[:,:,:,18:20]),"Unmatched feature export")
        return x


def route(src,j,x,w):
    fold=src[1]
    base,size,owner,d,c,raw,valid,won,lost,pred,arrays=dimensions(src,j)
    truth=base.sum(2)
    common=base.diagonal(axis1=1,axis2=2)
    total=base.sum(1)
    neg=truth[:,:C]==0
    prior=np.stack([common,total-common,truth-common],1)[:,:,:C]
    check(neg.sum()==231,"DensePASS queries")
    plain=arrays["features"]
    conf=np.concatenate([plain,x[:,:,:9]],2)
    inputs=[plain,conf]+[np.concatenate([conf,extra],2) for extra in
                         [x[:,:,9:11],x[:,:,18:27],x[:,:,9:18],x[:,:,16:17]]]
    scores=np.zeros((len(SPLITS),len(inputs),100,C))
    gates=np.zeros((len(CAPS),*scores.shape),bool)
    cuts=np.zeros((len(CAPS),len(SPLITS),len(inputs),5,4))
    models={}
    for k in range(5):
        te=fold==k
        for h,(a,b) in enumerate(SPLITS):
            cal=(fold==(k+a)%5)|(fold==(k+b)%5)
            fit=~(te|cal)
            check(fit.sum()==cal.sum()==40 and te.sum()==20 and not (te&cal).any(),"Fold overlap")
            for m,z in enumerate(inputs):
                _,v,_,coef=predict(z,fit,prior[fit])
                v=v.round(7)
                scores[h,m,te]=v[te]
                if h==0:
                    models[NAMES[m]+"_"+str(k)]=coef
                for i,cap in enumerate(CAPS):
                    rec=calibrate(v[cal],size[cal],neg[cal],cap,True)
                    cuts[i,h,m,k]=rec
                    gates[i,h,m,te]=(size[te]>=16)&(v[te]>rec[0])
    check(np.array_equal(gates[:,0,0],arrays["gates"][:,GATES.index("dual40")]),"Dual drift")
    def count(cls,v):
        return np.bincount(owner*C+cls,weights=v,minlength=100*C).reshape(100,C).astype(np.int64)
    # Restrict to the previously fitted macro action. Its training set excludes
    # the test image. The proposed ranker never reads macro labels or outputs.
    use=pred["macro"]
    owner,d,c,valid,won,lost=[v[use] for v in (owner,d,c,valid,won,lost)]
    def assess(gate,weights):
        apply=gate[owner,c]&gate[owner,d]
        a,p=common.copy(),total.copy()
        a[:,:C]+=count(c,won*apply)-count(d,lost*apply)
        p[:,:C]+=count(c,valid*apply)-count(d,valid*apply)
        check((a>=0).all() and (a<=p).all() and (a<=truth).all()
              and np.array_equal(p.sum(1),total.sum(1)),"Local count drift")
        v,alarms=evaluate(a,truth,p,gate,weights)
        check(not np.any(alarms&~(neg&gate&(size>=16))),"Alarm envelope")
        return v,alarms
    results={}
    for i,cap in enumerate(CAPS):
        main={}
        tracks={}
        diffs={}
        rows=np.zeros((len(SPLITS),len(inputs),1+len(STATS)))
        for h in range(len(SPLITS)):
            for m,name in enumerate(NAMES):
                v,alarms=assess(gates[i,h,m],w if h==0 else w[:1])
                rows[h,m]=[int(alarms.sum()),*[v[k][0] for k in STATS]]
                if h==0:
                    tracks[name]=v
                    main[name]=dict(alarms=int(alarms.sum()),**{k:ci(v[k]) for k in STATS})
                    models["alarm_"+str(cap)+"_"+name]=alarms
        old=read(PRIOR/"metrics.json")["profiles"][ROUTES[j]]["results"][str(cap)]["gates"]["dual40"]["arms"]["macro"]
        for k in STATS:
            check(abs(main["dual40"][k][0]-old[k])<1e-6,"Anchor metric "+k)
        for name in NAMES:
            for ref in ("dual40","confidence","text_size","rotated"):
                if name==ref:
                    continue
                a,b=tracks[name],tracks[ref]
                diffs[name+"-"+ref]={k:ci(a[k]-b[k]) for k in STATS}
        results[str(cap)]=dict(primary=main,contrasts=diffs,split_values=rows.tolist(),
                               sensitivity_mean=rows.mean(0).tolist())
        print(ROUTES[j],cap,[(k,v["alarms"],round(v["positive_recall"][0],3)) for k,v in main.items()],flush=True)
    return results,dict(scores=scores,gates=gates,calibration=cuts,**models)


def run(verify):
    src=load()
    x=features(src[0],src[5])
    check(read(OUT/"design.json")["policies"]==NAMES,"Policy order")
    w=np.vstack([np.ones(100),np.random.default_rng(SEED).multinomial(100,np.full(100,.01),DRAWS)])
    report=dict(names=NAMES,columns=["alarms",*STATS],sem=SEM,text=TEXT,
        splits=np.asarray(SPLITS).tolist(),seed=SEED,draws=DRAWS,code=digest(Path(__file__)),
        design=digest(OUT/"design.json"),features=digest(OUT/"features.npz"),
        prior=digest(PRIOR/"metrics.json"),profiles={})
    for j,r in enumerate(ROUTES):
        metrics,data=route(src,j,x[j],w)
        path=OUT/(r+".npz")
        if verify:
            with np.load(path,allow_pickle=False) as z:
                same(data,dict(z))
        else:
            with path.open("xb") as f:
                np.savez_compressed(f,**data)
        report["profiles"][r]=dict(metrics=metrics,arrays=digest(path))
    if verify:
        same(report,read(OUT/"metrics.json"))
        print("PASS all three paths, score fits, split thresholds, decisions and paired comparisons")
    else:
        write(OUT/"metrics.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["score","verify"])
    run(p.parse_args().stage=="verify")
