"""R13 image-level excess-risk control and first-order native mIoU decisions.

python scripts/paper/round13_i1.py score
python scripts/paper/round13_i1.py verify

Only NumPy and the published summaries of prior rounds are used.
"""
import argparse
from round12_joint import (ROOT,Path,np,load,read,digest,same,check,write,ci,SEED,DRAWS,
                           ROUTES,CAPS,C,STRIDE,POLICIES,OUT as PREVIOUS)
from round10_presence import predict,RIDGE

OUT=ROOT/"results/round13/i1"
GATES=("legacy","empirical80","area80","stable80","area40","dual40")
ACTIONS=("unchanged","semantic","direct","joint","tp_refit","macro_sem","macro_rotated","macro")
POOL=256
GATE_METRICS=("negative_fpr","positive_recall","mask11","miou13","fp","correct13")
ACTION_METRICS=("miou13","accuracy13","correct13","positive_recall","mask11","fp","negative_fpr")


def calibrate(scores,area,negative,cap,crc):
    """Strict acceptance. Group-level excess A-alpha*M has upper bound 11*(1-alpha)."""
    bad=np.sort(scores[negative&(area>=16)])[::-1]
    absent=int(negative.sum())
    budget=(cap*absent-(100-cap)*C*int(crc))//100
    if budget<0:
        cut=1.e30
    else:
        cut=bad[budget] if budget<len(bad) else -1.e30
    accepted=int((bad>cut).sum())
    check(accepted<=max(0,budget) and np.isfinite(scores).all(),"Calibration constraint")
    return [float(cut),absent,accepted,budget]


def gates(area,stable,x,base,fold,legacy):
    """Use only pre-edit geometric support and semantic probabilities for ranking."""
    result=np.zeros((len(CAPS),len(GATES),100,C),bool)
    records=np.zeros((5,len(CAPS),len(GATES)-1,4))
    actual=base.sum(2)[:,:C]
    negative=actual==0
    tp=base.diagonal(axis1=1,axis2=2)[:,:C]
    prior=np.stack([tp,base.sum(1)[:,:C]-tp,actual-tp],1)
    coefs=[]
    for k in range(5):
        test=fold==k
        tune=(fold==(k+1)%5)|(fold==(k+2)%5)
        fit=~(test|tune)
        check(test.sum()==20 and tune.sum()==fit.sum()==40 and not np.any(test&tune),"Split")
        _,q,_,params=predict(x,fit,prior[fit])
        coefs.append(params)
        scores=(area,area,stable,area,q.round(7))
        for i,cap in enumerate(CAPS):
            result[i,0,test]=area[test]>legacy[k,i]
            for j,v in enumerate(scores):
                cal=tune if j>=3 else ~test
                rec=calibrate(v[cal],area[cal],negative[cal],cap,j!=0)
                records[k,i,j]=rec
                result[i,j+1,test]=(area[test]>=16)&(v[test]>rec[0])
    return result,records,np.stack(coefs)


def table(key,n,c,d,context,levels,train,union,iou):
    """Fit three-outcome probabilities. Context priors do not see any held-out labels."""
    pair=key*levels+context
    def reduce(weights):
        return np.bincount(pair[train],weights=weights[train],minlength=C*C*levels).reshape(C*C,levels)
    a,b,m=[reduce(v) for v in (c,d,n)]
    check(np.all(a+b<=m),"Outcome decomposition")
    def estimate(count):
        prior=(count.sum(0)+1)/(m.sum(0)+3)
        return (count+POOL*prior)/(m+POOL)
    qa,qb=estimate(a),estimate(b)
    src,dst=np.divmod(np.arange(C*C),C)
    def marginal(q,cls):
        return ((1+iou[cls,None])*q-iou[cls,None])/union[cls,None]
    return marginal(qa,dst)>marginal(qb,src),qa>qb


def decisions(base,tables,fold,owner,sig,pixel,valid,won,lost):
    pair=sig//800
    geom=(sig//32)%25
    flags,shift=(sig//8)%4,(sig//2)%4
    u=geom*16+pixel//4
    index=fold[owner]
    pred=dict(unchanged=np.zeros(len(owner),bool),direct=flags==2,
        semantic=tables["semantic"][index,pair,u],joint=tables["joint"][index,pair,u*4+flags])
    params={}
    for k in range(5):
        pooled=base[fold!=k].sum(0)
        tp=pooled.diagonal()[:C]
        union=(pooled.sum(0)[:C]+pooled.sum(1)[:C]-tp)
        check(union.min()>0,"Missing training class")
        params["prices_"+str(k)]=np.stack([union,tp])
        test=index==k
        for name,ctx,levels in (("macro_sem",u,400),("macro_rotated",u*4+shift,1600),
                                ("macro",u*4+flags,1600)):
            best,micro=table(pair,valid,won,lost,ctx,levels,~test,union,tp/union)
            for policy,pick in [(name,best)]+([("tp_refit",micro)] if name=="macro" else []):
                if policy not in pred:
                    pred[policy]=np.zeros(len(owner),bool)
                pred[policy][test]=pick[pair[test],ctx[test]]
                params[policy+"_"+str(k)]=np.packbits(pick,axis=1)
    return pred,params


def dimensions(source,j):
    ids,fold,legacy,tables,native,area,off,delta,hist=source
    start=100*j
    base=native[start:start+100].astype(np.int64)
    size=area[start:start+100].astype(np.int64)
    edges=off[start:start+101]
    owner=np.repeat(np.arange(100),np.diff(edges))
    code=np.concatenate([np.cumsum(delta[a:b])-1 for a,b in zip(edges,edges[1:])])
    rows=hist[edges[0]:edges[-1]]
    sig,pix=np.divmod(code,STRIDE)
    d,c=np.divmod(sig//800,C)
    ix=np.arange(len(rows))
    won,lost=rows[ix,c],rows[ix,d]
    raw=rows.sum(1)
    valid=raw-rows[:,13]
    def count(cls,v):
        return np.bincount(owner*C+cls,weights=v,minlength=100*C).reshape(100,C)
    # Only raw support mass enters features. Text and label states are summed away.
    geom=(sig//32)%25
    near,wide=np.divmod(geom,5)
    disputed=(near>=3)|(sig%2==1)|(pix%2==1)
    stable=size-count(d,raw*disputed)
    out=count(d,raw)
    check(np.all((out==0)|(size-out>=16)) and np.all(stable>=0),"Core size")
    stats=[np.log1p(size),np.log1p(stable),np.log1p(out),np.log1p(count(c,raw)),out/size.clip(1)]
    for v in (near,wide,pix//8,(pix//4)%2,pix%2,sig%2):
        stats.append(count(d,raw*v)/out.clip(1))
    x=np.concatenate([np.stack(stats,2),np.broadcast_to(np.eye(C),(100,C,C))],2)
    keep,record,coef=gates(size,stable,x,base,fold,legacy)
    pred,model=decisions(base,tables,fold,owner,sig,pix,valid,won,lost)
    arrays=dict(gates=keep,calibration=record,coefficients=coef,features=x,**model)
    return base,size,owner,d,c,raw,valid,won,lost,pred,arrays


def evaluate(correct,truth,prediction,gate,w):
    a,b,s=w@correct,w@truth,w@prediction
    cls=100*a/(b+s-a).clip(1)
    score=dict(miou13=cls.mean(1),accuracy13=100*a.sum(1)/b.sum(1),
               correct13=a.sum(1),mask11_native=cls[:,:C].mean(1))
    y=truth[:,:C]
    mask_tp=correct[:,:C]*gate
    mask_area=prediction[:,:C]*gate
    tp,raw=w@mask_tp,w@mask_area
    score["mask11"]=(100*tp/(raw+b[:,:C]-tp).clip(1)).mean(1)
    score["fp"]=(raw-tp).sum(1)
    score["tp"]=tp.sum(1)
    pos=y>0
    alarms=(~pos)&(mask_area>=16)
    def mean(val,den):
        return 100*(w@val.sum(1))/(w@den.sum(1)).clip(1)
    score["negative_fpr"]=mean(alarms,~pos)
    score["positive_recall"]=mean(mask_tp/y.clip(1),pos)
    score["positive_iou"]=mean(mask_tp/(y+mask_area-mask_tp).clip(1),pos)
    return score,alarms


def contrast(a,b,fields):
    return {k:ci(a[k]-b[k]) for k in fields}


def route(source,j,w,old):
    base,size,owner,d,c,raw,valid,won,lost,pred,arrays=dimensions(source,j)
    truth=base.sum(2)
    assume=truth[:,:C]==0
    common=base.diagonal(axis1=1,axis2=2)
    total=base.sum(1)
    ids=owner*C
    def count(cls,v):
        return np.bincount(ids+cls,weights=v,minlength=100*C).reshape(100,C).astype(np.int64)
    result={}
    for b,cap in enumerate(CAPS):
        previous=old[ROUTES[j]+"_"+str(cap)]
        block=result[str(cap)]=dict(gates={})
        frozen={}
        for g,name in enumerate(GATES):
            gate=arrays["gates"][b,g]
            active=gate[owner,d]&gate[owner,c]
            bound=assume&(size>=16)&gate
            details=block["gates"][name]=dict(accepted=int(gate.sum()),possible_alarms=int(bound.sum()),
                    raw_candidates=int(raw[active].sum()),valid_candidates=int(valid[active].sum()),arms={})
            values={}
            frames=[]
            for arm in ACTIONS:
                apply=pred[arm]&active
                fix,damage=won*apply,lost*apply
                adj=valid*apply
                correct=common.copy()
                pixels=total.copy()
                correct[:,:C]+=count(c,fix)-count(d,damage)
                pixels[:,:C]+=count(c,adj)-count(d,adj)
                changed=size+count(c,raw*apply)-count(d,raw*apply)
                check(np.all(correct>=0) and np.all(correct<=pixels) and np.all(correct<=truth)
                      and np.array_equal(pixels.sum(1),total.sum(1))
                      and np.all(pixels[:,:C]<=changed) and np.array_equal(size>=16,changed>=16)
                      and (correct-common).sum()==fix.sum()-damage.sum(),"Inconsistent exchange")
                if name=="legacy" and arm in POLICIES:
                    ref=previous[:,POLICIES.index(arm)]
                    check(np.array_equal(ref.diagonal(axis1=1,axis2=2),correct) and
                          np.array_equal(ref.sum(1),pixels),"R12 matched baseline")
                v,alarms=evaluate(correct,truth,pixels,gate,w)
                check(not np.any(alarms&~bound),"Violation of raw upper envelope")
                if arm=="unchanged":
                    initial=alarms
                if arm=="joint":
                    frozen[name]=v
                values[arm]=v
                frames.append(np.stack([correct,truth,pixels],1))
                details["arms"][arm]=dict(**{k:float(t[0]) for k,t in v.items()},
                     alarms=int(alarms.sum()),alarm_flips=int((alarms!=initial).sum()),
                     fp_ci=ci(v["negative_fpr"]),corrected=int(fix.sum()),damaged=int(damage.sum()),
                     raw_exchanges=int(raw[apply].sum()),valid_exchanges=int(adj.sum()))
            details["delta"]={"macro-"+a:contrast(values["macro"],v,ACTION_METRICS)
                              for a,v in values.items() if a!="macro"}
            arrays[str(cap)+"_"+name]=np.stack(frames,1)
        pairs=(("area80","legacy"),("area80","empirical80"),("stable80","area80"),
               ("dual40","area40"),("dual40","area80"))
        block["gate_delta"]={a+"-"+k:contrast(frozen[a],frozen[k],GATE_METRICS) for a,k in pairs}
        primary=block["gates"]["area80"]
        print(ROUTES[j],cap,"alarms",primary["arms"]["joint"]["alarms"],
              "macro-direct",primary["delta"]["macro-direct"]["miou13"],flush=True)
    return result,arrays


def run(verify):
    old=read(PREVIOUS/"metrics.json")
    check(old["code"]==digest(Path(__file__).with_name("round12_joint.py"))
          and old["paired"]==digest(PREVIOUS/"paired.npz")
          and old["counts"]==digest(PREVIOUS/"counts.json"),"R12 hash")
    source=load()
    report=dict(code=digest(Path(__file__)),design=digest(OUT/"design.json"),
             dual=digest(Path(__file__).with_name("round10_presence.py")),prior=digest(PREVIOUS/"metrics.json"),
             seed=SEED,draws=DRAWS,pool=POOL,ridge=RIDGE,gates=list(GATES),actions=list(ACTIONS),
             columns=["correct","truth","predicted"],profiles={})
    w=np.vstack([np.ones(100),np.random.default_rng(SEED).multinomial(100,np.full(100,.01),DRAWS)])
    with np.load(PREVIOUS/"paired.npz",allow_pickle=False) as old:
        for j,p in enumerate(ROUTES):
            r,z=route(source,j,w,old)
            path=OUT/(p+".npz")
            if verify:
                with np.load(path,allow_pickle=False) as expected:
                    same(z,dict(expected))
            else:
                with path.open("xb") as stream:
                    np.savez_compressed(stream,**z)
            report["profiles"][p]=dict(results=r,arrays=digest(path))
    if verify:
        same(report,read(OUT/"metrics.json"))
        print("PASS R13 image-calibrated risk, class prices, native margins, alarm bounds and intervals")
    else:
        write(OUT/"metrics.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["score","verify"])
    run(parser.parse_args().stage=="verify")
