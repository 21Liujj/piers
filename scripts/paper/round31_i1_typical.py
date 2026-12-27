"""Class-conditional region typicality from source training images only."""
import argparse
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parents[2]/"results/round31/i1_typical"
PRIOR_DF=4
ARMS=["semantic31","centered32","uniform","semantic_geometry","centered_geometry","typical"]


def typicality(geom,contrast,train,tp):
    """Two distances to true-hit class prototypes. One whole training image left out."""
    x = np.dstack((geom,contrast)).astype(np.float64)
    if (x.shape!=(len(train),11,4) or train.dtype!=bool or tp.shape!=(train.sum(),11)
            or not np.isfinite(x).all() or np.any(tp<0)):
        raise ValueError("Source feature shape or values")
    used = np.zeros((*x.shape[:2],1),bool)
    used[train,:,0] = tp>=16
    def leave_one(v):
        return v.sum(0,keepdims=True)-v
    n = leave_one(used.astype(np.int64))
    s = leave_one(used*x)
    q = leave_one(used*x*x)
    total = n.sum(1,keepdims=True)
    df = total-(n>0).sum(1,keepdims=True)
    if (df<=0).any():
        raise ValueError("Insufficient pooled support")
    center = np.where(n>0,s/n.clip(1),s.sum(1,keepdims=True)/total)
    scatter = (q-s*s/n.clip(1)).clip(0)
    pooled = scatter.sum(1,keepdims=True)/df
    var = (scatter+PRIOR_DF*pooled)/((n-1).clip(0)+PRIOR_DF)
    residual = (x-center)**2/var.clip(1e-6)
    result = np.stack([residual[:,:,:3].mean(2),residual[:,:,3]],axis=2)
    result[geom[:,:,0]==0] = 0.
    return result


def main(verify):
    from round26_i1_scores import (inputs, schedule, decide, replay, read, write, digest,
        check, same, predict, SPLITS, CLASSES, SEED, DRAWS)
    from round28_i1_rival import OUT as RIVAL, rivals
    from round25_i1_consensus import decode
    plan=read(OUT/"design.json")
    check(plan["arms"]==ARMS,"Hypotheses")
    data=inputs()
    baseline=read(RIVAL/"metrics.json")
    old=decode(baseline,"gates_hex")
    area,fold,counts=(data[k] for k in ("area","fold","counts"))
    neg=data["truth"][:,:11]==0
    x=data["x"]["24_centered32"]
    geom=x[:,:,[0,28,29]]
    same(geom[:,:,0],np.log1p(area))
    check(geom[:,:,1:].min()>=0 and geom[:,:,1:].max()<=1,"Latitude range")
    z=rivals(data["ids"],area)[0][-1]
    uniform=np.dstack((x,z))
    gates=np.zeros((6,len(ARMS),100,11),bool)
    cuts=np.zeros((6,len(ARMS),5,4))
    novelty=np.zeros((6,100,11,2))
    support=np.zeros((6,5,11),np.int64)
    for h,k,tr,cal,te in schedule(fold):
        tp=counts[tr,0]
        support[h,k]=(tp>=16).sum(0)
        d=typicality(geom,z,tr,tp)
        novelty[h,te]=d[te]
        if h==0:
            # For a training image the full leave-out computation has to equal
            # rebuilding the prototype without that image in the training set.
            idx=np.flatnonzero(tr)[0]
            fewer=tr.copy()
            fewer[idx]=False
            same(d[idx],typicality(geom,z,fewer,counts[fewer,0])[idx])
            # Other calibration/test covariates cannot change train or test features.
            shifted=geom.copy()
            shifted[cal]=2.
            same(d[~cal],typicality(shifted,z,tr,tp)[~cal])
        designs=(x[:,:,:31],x,uniform,np.dstack((x[:,:,:31],d[:,:,0])),
                 np.dstack((x,d[:,:,0])),np.dstack((uniform,d)))
        for i,features in enumerate(designs):
            score=predict(features,tr,counts[tr])[1]
            _,g,c=decide(score,area,neg,cal,te)
            gates[h,i,te]=g
            cuts[h,i,k]=c
            if i<3:
                check(np.array_equal(g,old[h,baseline["arms"].index(ARMS[i]),te]),"R28 drift")
    report=replay(data,gates,ARMS,[(5,0),(5,1),(5,2),(5,3),(5,4),(3,0),(4,1)])
    def changes(group):
        return {data["ids"][i]+"_"+CLASSES[c]:dict(
                d=novelty[:,i,c].tolist(),rejected=(~gates[:,:,i,c]).astype(int).tolist())
                for i,c in np.argwhere(group)}
    lost=data["known"] & (~gates).any((0,1))
    report.update(code=digest(Path(__file__)),design=digest(OUT/"design.json"),
              replay=digest(Path(__file__).with_name("round26_i1_scores.py")),
              reference=digest(RIVAL/"metrics.json"),seed=SEED,draws=DRAWS,prior_df=PRIOR_DF,
              splits=np.asarray(SPLITS).tolist(),cuts=cuts.tolist(),support=support.tolist(),
              locked=changes(data["locked"]),lost=changes(lost))
    if verify:
        same(report,read(OUT/"metrics.json"))
    else:
        write(OUT/"metrics.json",report)
    print("PASS source-only spatial and language prototypes, leave-one-image-out and fixed controls")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=["score","verify"])
    main(ap.parse_args().mode=="verify")
