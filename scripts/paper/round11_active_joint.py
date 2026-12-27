"""Supervised budget replay. Fit on the 86 sites only, freeze plans before scoring.

The unsupervised experiment keeps its original protocols. In this additional
study the former replication sites become the training data. The policies use
the same 2x crop, output mask and memory state for every selected location.
"""
import argparse
import json
from pathlib import Path

from round9_verify import interval, np, weights
from round10_seam import choose as top_k, stats, iou
from round11_active import (ROOT, POLICIES, ARMS, CANDIDATES, REGIONS, read, digest,
                            require, choose)

SRC=ROOT/"results/round11/active"
OUT=ROOT/"results/round11/active_joint"
REG=.10
INPUTS=["log_entropy","log_dispersion","log_balanced_entropy","log_value",
        "rel_entropy","rel_dispersion","rel_balanced_entropy","rel_value",
        "vertical_offset","squared_vertical_offset"]
RULES=["entropy","value","joint","pixel","window_only","image_only","center"]
PARTS=["syn","dense"]
PAIRS=([("joint",k) for k in RULES+["base"] if k!="joint"]+
       [("pixel","entropy"),("pixel","base"),("window_only","entropy"),
        ("image_only","entropy"),("value","entropy"),("entropy","base")])


def save(file,data):
    with file.open("x",encoding="utf8") as f:
        json.dump(data,f,indent=2,allow_nan=False)


def design(scores,indices):
    require(np.array_equal(indices,np.stack([choose(s) for s in scores])),"Input plans changed")
    require(np.all(scores>=0) and np.isfinite(scores).all(),"Invalid scores")
    s=scores.astype(np.float64).transpose(0,2,1)
    v=s[np.arange(len(s))[:,None],indices]
    logs=np.log(v+1e-8)
    rel=logs-np.log(s.mean(1,keepdims=True)+1e-8)
    y=(np.asarray(CANDIDATES)[indices,1:2]-200)/100
    # Duplicated proposals are a single physical action. Give each site
    # weight one irrespective of its number of distinct proposals.
    unique=np.ones_like(indices,dtype=bool)
    for j in range(1,indices.shape[1]):
        unique[:,j]=~(indices[:,j,None]==indices[:,:j]).any(axis=1)
    return np.concatenate([logs,rel,y,y*y],axis=2),unique


def inputs(part,read_outcomes):
    path=SRC/(part+"_paired.npz")
    # Held-out plans use only the two pre-observation fields, image and site IDs.
    with np.load(path,allow_pickle=False) as f:
        ids,groups,indices=f["ids"],f["groups"],f["plan"]
        x,unique=design(f["scores"],indices)
        h=None
        if read_outcomes:
            require(f["arms"].tolist()==ARMS and f["regions"].tolist()==REGIONS,"Arm order")
            h=f["hist"][:,[ARMS.index(k) for k in ["base",*POLICIES]]]
            require(np.all(h>=0) and np.array_equal(h[:,:,0],h[:,:,1]+h[:,:,3]),"Invalid regions")
            truth=h.reshape(*h.shape[:3],13,13).sum(-1)
            require(np.all(truth==truth[:,:1]),"Unequal label mass")
    n=dict(replica=86,syn=80,dense=100)[part]
    require(len(set(ids))==len(ids)==len(set(groups))==n,"Site count")
    return dict(ids=ids,groups=groups,plan=indices,x=x,unique=unique,h=h,source=digest(path))


def train(data):
    x=data["x"]
    a=stats(data["h"][:,:,0])
    t,u=a[:,0].mean(0)
    dt,du=(a[:,1:]-a[:,:1]).transpose(2,0,1,3)
    grad=np.divide(dt*u-t*du,u*u,out=np.zeros_like(dt),where=u>0)
    pixels=data["h"][:,0,0].sum(1)
    y=100*np.stack([grad.mean(2),dt.sum(2)/pixels[:,None]],axis=-1)
    uniq=data["unique"]
    w=(uniq/uniq.sum(1,keepdims=True))[uniq,None]/len(x)
    require(np.isclose(w.sum(),1),"Bad fitting weights")
    x,y=x[uniq],y[uniq]
    mean,offset=(x*w).sum(0),(y*w).sum(0)
    sd=np.sqrt(((x-mean)**2*w).sum(0)).clip(.001)
    z=(x-mean)/sd
    coef=np.linalg.solve(z.T@(w*z)+REG*np.eye(z.shape[1]),z.T@(w*(y-offset)))
    return dict(mean=mean.tolist(),sd=sd.tolist(),offset=offset.tolist(),
                weights=coef.tolist(),n_unique=len(z),reference=data["source"])


def decisions(data,model):
    x=data["x"]
    p=((x-model["mean"])/model["sd"]) @ model["weights"]+model["offset"]
    pred=np.where(data["unique"][:,:,None],p,-np.inf)
    require(np.isfinite(p).all(),"Nonfinite prediction")
    e,v=POLICIES.index("entropy"),POLICIES.index("value")
    ie=np.full(len(x),e)
    iv=np.full(len(x),v)
    # Predicted gains identify a site and a proposal per site. Cross the
    # selected sites with the alternative window rule to diagnose each factor.
    j,t=pred.argmax(1).T
    choices=np.stack([ie,iv,j,t,j,ie,np.zeros(len(x),int)])
    sev=x[:,e,0]
    val=x[:,v,3]
    best,second=pred.max(1).T
    score=np.stack([sev,val,best,second,sev,best,sev])
    rank=np.stack([np.lexsort((data["ids"],-s)) for s in score])
    return dict(ids=data["ids"],groups=data["groups"],rules=np.array(RULES),
                score=score,rank=rank,choices=choices)


def opportunity(data,plans,k):
    """Diagnostic only. Oracle optimizes net correct pixel count, NOT mIoU."""
    cm=data["h"][:,:,0].reshape(len(data["ids"]),-1,13,13)
    hits=np.trace(cm,axis1=-1,axis2=-2).astype(np.int64)
    delta=hits[:,1:]-hits[:,:1]
    best=delta.max(1)
    upper=int(np.sort(best)[-k:].sum())
    mean=((delta*data["unique"]).sum(1)/data["unique"].sum(1)).mean()
    report=dict(max_net_correct=upper,valid_pixels=int(cm[:,0].sum()),
                sites_with_any_improving_window=int((best>0).sum()),
                uniform_sites_unique_windows_mean=float(k*mean),policies={})
    for rule,order,actions in zip(RULES,plans["rank"],plans["choices"]):
        selected=order[:k]
        realized=delta[selected,actions[selected]]
        missed_sites=upper-int(best[selected].sum())
        missed_windows=int((best[selected]-realized).sum())
        require(min(missed_sites,missed_windows)>=0 and
                int(realized.sum())+missed_sites+missed_windows==upper,"Pixel opportunity identity")
        report["policies"][rule]=dict(net_correct=int(realized.sum()),
                positive_sites=int((realized>0).sum()),negative_sites=int((realized<0).sum()),
                missed_by_site_choice=missed_sites,missed_by_window_choice=missed_windows)
    return report


def evaluate(data,plans):
    h=data["h"]
    n=len(h)
    w=weights(n)
    all_stats=stats(h)
    est=all_stats[:,0].reshape(n,-1)
    start=w@est
    increments=all_stats[:,1:].reshape(n,len(POLICIES),-1)-est[:,None]
    delta=increments[np.arange(n)[None,:],plans["choices"]]
    output={}
    for pct in (25,100):
        k=n*pct//100
        counts=[top_k(w,r,k) for r in plans["rank"]]
        maxs={a:start+c@d for a,c,d in zip(RULES,counts,delta)}
        maxs["base"]=start
        require(np.array_equal(counts[0],counts[4]) and np.array_equal(counts[2],counts[5]),
                "Site controls changed")
        regions={}
        for j,name in enumerate(REGIONS):
            scores={a:iou(m[:,26*j:26*(j+1)]) for a,m in maxs.items()}
            if pct==100:
                require(np.array_equal(scores["entropy"],scores["image_only"])
                        and np.array_equal(scores["joint"],scores["window_only"]),"100% budget")
            regions[name]=dict(mIoU={a:float(v[0]) for a,v in scores.items()},
                delta_pp={a+"-"+b:interval(scores[a]-scores[b]) for a,b in PAIRS},
                interaction_pp=interval(scores["joint"]-scores["window_only"]
                                        -scores["image_only"]+scores["entropy"]))
        a,b=counts[0][0].astype(bool),counts[2][0].astype(bool)
        pos=data["plan"][np.arange(n)[None,:],plans["choices"]]
        output[str(pct)]=dict(k=k,total_forwards=18*n+k,regions=regions,
            pixel_opportunity_posthoc=opportunity(data,plans,k),
            common_sites=int((a&b).sum()),same_window_on_common_sites=int(
                ((a&b)&(pos[0]==pos[2])).sum()))
    return output


def same(x,y):
    if isinstance(x,dict):
        require(x.keys()==y.keys(),"Archive keys")
        for k in x:
            same(x[k],y[k])
    elif isinstance(x,str) or (isinstance(x,list) and x and isinstance(x[0],str)):
        require(x==y,"Metadata")
    else:
        np.testing.assert_allclose(x,y,rtol=0,atol=1e-8)


def run(stage):
    protocol=dict(code=digest(Path(__file__)),inputs=INPUTS,ridge=REG,rules=RULES,
        candidates=POLICIES,budgets=[25,100],seed=1234,draws=10000,
        primary="25% quota, SynPASS 80, full mIoU, joint minus entropy.",
        secondary="DensePASS transfer, 100%, regions, image and window exchange, net pixels. "
                  "Oracle net correct pixels only as a post hoc diagnostic on the five proposals.",
        model="Estimate first-order pooled mIoU and net pixel gains on 86 R10 replication sites. "
              "The latter are training data here. Equal mass per site, uniform over distinct windows.",
        scope="Additional supervised replay on historical predictions. No new GPU inferences. "
              "Pointwise paired bootstrap conditional on this fit. Re-rank to fill every quota.")
    if stage=="fit":
        OUT.mkdir(exist_ok=False,parents=True)
        save(OUT/"protocol.json",protocol)
    else:
        same(protocol,read(OUT/"protocol.json"))
    data=inputs("replica",True)
    model=train(data)
    if stage=="fit":
        save(OUT/"model.json",model)
        print("fit",model["n_unique"],"distinct windows across 86 locations")
        return
    same(model,read(OUT/"model.json"))
    records={}
    for part in PARTS:
        d=inputs(part,False)
        require(not set(d["groups"]).intersection(data["groups"]),"Training overlap")
        plan=decisions(d,model)
        path=OUT/(part+"_plan.npz")
        if stage=="plan":
            with path.open("xb") as f:
                np.savez_compressed(f,**plan)
        else:
            with np.load(path) as f:
                require(set(f.files)==set(plan),"Plan fields")
                for k,v in plan.items():
                    if k=="score":
                        np.testing.assert_allclose(v,f[k],rtol=0,atol=1e-9)
                    else:
                        np.testing.assert_array_equal(v,f[k])
        records[part]=dict(source=d["source"],plan=digest(path))
    lock=dict(protocol=digest(OUT/"protocol.json"),model=digest(OUT/"model.json"),records=records)
    if stage=="plan":
        save(OUT/"frozen.json",lock)
        print("Frozen plans",PARTS)
        return
    same(lock,read(OUT/"frozen.json"))
    base=read(SRC/"metrics.json")
    report=dict(frozen=digest(OUT/"frozen.json"),primary=protocol["primary"])
    for part in PARTS:
        d=inputs(part,True)
        report[part]=evaluate(d,decisions(d,model))
        for r in REGIONS:
            for method in ("base","entropy","value","center"):
                same(report[part]["100"]["regions"][r]["mIoU"][method],
                     base[part][r]["mIoU"][method])
        print(part,report[part]["25"]["regions"]["full"]["delta_pp"]["joint-entropy"])
    if stage=="score":
        save(OUT/"metrics.json",report)
    else:
        same(report,read(OUT/"metrics.json"))
        print("PASS model, plans, budgeted replay and paired intervals")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["fit","plan","score","verify"])
    run(p.parse_args().stage)
