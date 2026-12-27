"""Post hoc class-pair hierarchy on the R13 frozen area-CRC subset."""
import argparse
from round13_i1 import (np,Path,OUT,load,read,digest,write,ci,same,check,POOL,CAPS,C,STRIDE,DRAWS,SEED,
                        ROUTES,GATES,ACTIONS,evaluate,contrast,ACTION_METRICS)


def blur(counts,axis):
    left=np.take(counts,[0,0,1,2,3],axis=axis)
    right=np.take(counts,[1,2,3,4,4],axis=axis)
    return (2*counts+left+right)/4


def models(key,train,n,won,lost,confusion):
    def count(v):
        return np.bincount(key[train],weights=v[train],minlength=C*C*1600).reshape(C*C,5,5,16,4)
    data=np.stack([count(won),count(lost),count(n-won-lost)],-1)
    def post(v,prior):
        return (v+POOL*prior)/(v.sum(-1,keepdims=True)+POOL)
    pair=data.sum((1,2,3,4),keepdims=True)
    prior=(pair+1)/(pair.sum(-1,keepdims=True)+3)
    text=post(data.sum((1,2,3),keepdims=True),prior)
    prob=post(data.sum((1,2),keepdims=True),text)
    smooth=blur(blur(data,1),2)
    same(data.sum((1,2)),smooth.sum((1,2)))
    tp=confusion.diagonal()[:C]
    union=confusion.sum(0)[:C]+confusion.sum(1)[:C]-tp
    iou=tp/union
    src,dst=np.divmod(np.arange(C*C),C)
    def price(q,k):
        return ((1+iou[k,None])*q-iou[k,None])/union[k,None]
    tables=[]
    for v in (data,smooth):
        p=post(v,prob).reshape(C*C,-1,3)
        tables.append((price(p[:,:,0],dst)>price(p[:,:,1],src)).ravel())
    return np.stack(tables)


def route(source,j,previous,w):
    _,fold,_,_,native,area,off,delta,hist=source
    sl=slice(j*100,j*100+100)
    base=native[sl].astype(np.int64)
    n=off[sl.start:sl.stop+1]
    owner=np.repeat(np.arange(100),np.diff(n))
    code=np.concatenate([np.cumsum(delta[a:b])-1 for a,b in zip(n,n[1:])])
    h=hist[n[0]:n[-1]]
    sig,pixel=np.divmod(code,STRIDE)
    pair=sig//800
    d,c=np.divmod(pair,C)
    key=pair*1600+((sig//32)%25)*64+(pixel//4)*4+(sig//8)%4
    raw=h.sum(1)
    valid=raw-h[:,13]
    a,b=h[np.arange(len(h)),c],h[np.arange(len(h)),d]
    tables=np.stack([models(key,fold[owner]!=k,valid,a,b,base[fold!=k].sum(0)) for k in range(5)])
    out=dict(tables=np.packbits(tables,axis=2))
    def count(k,v):
        return np.bincount(owner*C+k,weights=v,minlength=100*C).astype(np.int64).reshape(100,C)
    result={}
    for i,cap in enumerate(CAPS):
        gate=previous["gates"][i,GATES.index("area80")]
        active=gate[owner,d]&gate[owner,c]
        reference=previous[str(cap)+"_area80"]
        cases={}
        selected=[]
        samples={}
        for arm in ("direct","macro","hierarchy","smooth"):
            if arm in ACTIONS:
                tp,truth,pred=reference[:,ACTIONS.index(arm)].transpose(1,0,2)
            else:
                pick=active&tables[fold[owner],int(arm=="smooth"),key]
                truth=base.sum(2)
                tp=base.diagonal(axis1=1,axis2=2).copy()
                pred=base.sum(1)
                tp[:,:C]+=count(c,a*pick)-count(d,b*pick)
                pred[:,:C]+=count(c,valid*pick)-count(d,valid*pick)
                size=area[sl]+count(c,raw*pick)-count(d,raw*pick)
                check(np.array_equal(size>=16,area[sl]>=16) and np.all(pred[:,:C]<=size)
                      and tp.min()>=0 and np.all(tp<=pred) and np.all(tp<=truth)
                      and np.all(pred.sum(1)==truth.sum(1)),"Support violation")
                selected.append(np.stack([tp,truth,pred],1))
            v,alarms=evaluate(tp,truth,pred,gate,w)
            if arm=="direct":
                old=alarms
            check(not np.any(alarms&~(gate&(area[sl]>=16))),"Alarm envelope")
            samples[arm]=v
            cases[arm]=dict(**{k:float(z[0]) for k,z in v.items()},alarms=int(alarms.sum()),
                            alarm_flips=int((alarms!=old).sum()))
        out[str(cap)]=np.stack(selected,1)
        diffs={a+"-"+b:contrast(samples[a],samples[b],ACTION_METRICS)
               for a,b in (("smooth","direct"),("smooth","macro"),("smooth","hierarchy"),
                           ("hierarchy","direct"))}
        result[str(cap)]=dict(arms=cases,delta=diffs)
        print(ROUTES[j],cap,diffs["smooth-direct"]["miou13"],flush=True)
    return out,result


def run(verify):
    source=load()
    meta=read(OUT/"metrics.json")
    check(meta["code"]==digest(Path(__file__).with_name("round13_i1.py"))
          and meta["gates"]==list(GATES) and meta["actions"]==list(ACTIONS),"Primary protocol")
    report=dict(design=digest(OUT/"hierarchy_design.json"),code=digest(Path(__file__)),
                primary=digest(OUT/"metrics.json"),profiles={})
    w=np.vstack([np.ones(100),np.random.default_rng(SEED).multinomial(100,np.full(100,.01),DRAWS)])
    arrays={}
    for j,p in enumerate(ROUTES):
        file=OUT/(p+".npz")
        check(digest(file)==meta["profiles"][p]["arrays"],"Frozen controls")
        with np.load(file,allow_pickle=False) as z:
            data,stats=route(source,j,z,w)
        arrays.update({p+"_"+k:v for k,v in data.items()})
        report["profiles"][p]=stats
    dest=OUT/"hierarchy.npz"
    if verify:
        with np.load(dest,allow_pickle=False) as z:
            same(arrays,dict(z))
    else:
        with dest.open("xb") as f:
            np.savez_compressed(f,**arrays)
    report["arrays"]=digest(dest)
    if verify:
        same(report,read(OUT/"hierarchy.json"))
        print("PASS R13 post hoc hierarchy, smoothing and held-out comparisons")
    else:
        write(OUT/"hierarchy.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["score","verify"])
    run(parser.parse_args().mode=="verify")
