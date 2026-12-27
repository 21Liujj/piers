"""Optional use of local text evidence, with out-of-sample training utilities.

python scripts/paper/round11_i1_value.py score
python scripts/paper/round11_i1_value.py verify
"""
import argparse
from round11_i1_pixel import (OUT, read, digest, check, DRAWS, SEED, np, Path, NAMES, C, write,
    same, ci, ARMS, BUDGETS, POOL, load, metrics, archive, expand, fit)

CONTEXTS=400
RULES=("candidate_count","uncertain_count","uncertain_share","value")
COMPARE=("no_extra","candidate_count","uncertain_count","uncertain_share","all_extra")
QUOTAS=(5,10)


def learn(owner,pair,u,flags,fold,rows):
    """All inputs have already been filtered to the outer training images.

    The fit function produces predictions for each nonempty inner test fold
    from the other three nonempty folds. The empty outer fold contributes
    no labels. Training contests are not filtered by any fitted gate.
    """
    check(len(np.unique(fold[owner]))==4,"Outer fold isolation")
    old=fit(owner,pair,u,CONTEXTS,fold,rows)[0]
    new=fit(owner,pair,u*4+flags,CONTEXTS*4,fold,rows)[0]
    benefit=(new.astype(np.int64)-old)*(rows[:,2]-rows[:,3])
    def reduce(v):
        return np.bincount(pair*CONTEXTS+u,weights=v,minlength=C*C*CONTEXTS).reshape(C*C,CONTEXTS)
    total=reduce(benefit)
    n=reduce(rows[:,0])
    pooled=total.sum(0)/(n.sum(0)+POOL)
    table=(total+POOL*pooled)/(n+POOL)
    check(np.isfinite(table).all() and abs(table).max()<=1,"Utility range")
    return table


def collapse(owner,pair,u,uncertain,raw):
    """Merge all text states BEFORE allocation. No validation annotations or actions."""
    key=((owner*C*C+pair)*CONTEXTS+u)*2+uncertain
    unique,idx=np.unique(key,return_inverse=True)
    n=np.bincount(idx.reshape(-1),weights=raw).astype(np.int64)
    z,unc=np.divmod(unique,2)
    z,ctx=np.divmod(z,CONTEXTS)
    image,cls=np.divmod(z,C*C)
    check(n.sum()==raw.sum(),"Raw support")
    return image,cls,ctx,unc,n


def scores(semantic,table,fold,gate):
    image,cls,ctx,unc,n=semantic
    d,c=np.divmod(cls,C)
    used=n*(gate[image,d]&gate[image,c])
    def total(v):
        return np.bincount(image,weights=v,minlength=100)
    count=total(used)
    ambiguous=total(used*unc)
    value=total(used*table[fold[image],cls,ctx])
    return np.column_stack([count,ambiguous,ambiguous/count.clip(1),value])


def bootstrap(fold):
    rng=np.random.default_rng(SEED)
    groups=[]
    for k in range(5):
        ids=np.flatnonzero(fold==k)
        check(len(ids)==20,"Fold size")
        groups.append(np.vstack([ids,rng.choice(ids,size=(DRAWS,20),replace=True)]))
    return groups


def allocate(groups,priority,quota):
    """Integral choices. The first row is the original cohort, others are paired draws."""
    weight=np.zeros((DRAWS+1,100))
    rank=np.empty(100,int)
    rank[np.lexsort((np.arange(100),-priority))]=np.arange(100)
    for g in groups:
        ix=np.argsort(rank[g],axis=1,kind="stable")[:,:quota]
        keep=np.take_along_axis(g,ix,axis=1)
        np.add.at(weight,(np.arange(len(g))[:,None],keep),1)
    check(np.all(weight.sum(1)==5*quota),"Query quota")
    return weight


def compare(groups,score,quota,old,joint,bo,bj):
    check(np.array_equal(bo[:,1::2],bj[:,1::2]) and
          np.array_equal(old[:,0]+old[:,2],joint[:,0]+joint[:,2]) and
          np.all((joint[:,:2]-old[:,:2]).sum((1,2))==0),"Counterfactual support")
    neg=(old[:,0]+old[:,2])==0
    check(np.array_equal(neg&(old[:,1]>=16),neg&(joint[:,1]>=16)),"Negative alarms changed")
    all_images=allocate(groups,np.zeros(100),20)
    select={k:allocate(groups,score[:,j],quota) for j,k in enumerate(RULES)}
    # Annotation-dependent upper bound is computed strictly after all predictions.
    truth=(joint[:,0]-old[:,0]).sum(1)
    select["oracle"]=allocate(groups,truth,quota)
    select["no_extra"]=np.zeros_like(all_images)
    select["all_extra"]=all_images
    denom=all_images@bo[:,1]
    cases={}
    outcomes={}
    chosen={}
    for name,weight in select.items():
        check(np.all(weight<=all_images),"Invalid replicate")
        w=np.column_stack([all_images-weight,weight])
        z,_=metrics(np.concatenate([old,joint]),w,True)
        z["boundary_accuracy"]=100*((all_images-weight)@bo[:,0]+weight@bj[:,0])/denom
        z["gain"]=weight@truth
        check(np.array_equal(z["tp"]-all_images@old[:,0].sum(1),z["gain"]),
              "Value identity")
        cases[name]={k:float(v[0]) for k,v in z.items()}
        outcomes[name]=z
        chosen[name]=np.flatnonzero(weight[0]).tolist()
    z=outcomes["value"]
    for name,v in outcomes.items():
        if name in RULES:
            check(np.all(v["gain"]<=outcomes["oracle"]["gain"]),"Violated budgeted oracle")
    delta={}
    for name in (*COMPARE,"oracle"):
        v=outcomes[name]
        delta["value-"+name]={k:ci(z[k]-v[k]) for k in ("tp","fp","positive_iou","positive_recall",
                                                       "mask11","boundary_accuracy","negative_fpr")}
    # Expected TP gain of exactly uniform sampling without replacement within each fold.
    random_gain=(quota/20)*outcomes["all_extra"]["gain"]
    delta["value-random_expectation"]={"tp":ci(z["gain"]-random_gain)}
    return dict(arms=cases,selected_indices=chosen,delta=delta,
                overlap=len(set(chosen["value"])&set(chosen["uncertain_count"])),
                random_expected_gain=float(random_gain[0]),images=quota*5)


def profile(j,source,off,delta,counts,model):
    p,_,_,_,_,fold,_,_,keep=source
    owner,sig,rows,pixel,_,uncertain=expand(j,source,off,delta,counts)
    pair=sig//(32*25)
    geom=(sig//32)%25
    u=geom*16+pixel
    tables=[]
    for k in range(5):
        ix=fold[owner]!=k
        check(not np.any(fold[owner[ix]]==k),"Held-out image used in fitting")
        tables.append(learn(owner[ix],pair[ix],u[ix],(sig[ix]//8)%4,fold,rows[ix]))
    tables=np.stack(tables)
    semantic=collapse(owner,pair,u,uncertain,rows[:,0])
    groups=bootstrap(fold)
    report={}
    fitted={p+"_tables":tables}
    a,b=ARMS.index("pixel_geometry"),ARMS.index("pixel_joint")
    for cap in (30,20):
        label=p+"_"+str(cap)
        gate=keep[:,BUDGETS.index(cap)]
        priority=scores(semantic,tables,fold,gate)
        check(np.isfinite(priority).all(),"Score range")
        fitted[label+"_ranking"]=priority
        hist=model[label]
        boundary=model[label+"_boundary"]
        check(np.all(priority[:,0]>=boundary[:,a,1]) and
              np.all(priority[:,1]>=boundary[:,a,3]),"Raw versus valid support")
        block=report[str(cap)]={}
        for quota in QUOTAS:
            v=compare(groups,priority,quota,hist[:,a],hist[:,b],boundary[:,a],boundary[:,b])
            block[str(quota*5)]=v
            print(p,cap,quota*5,"gain",v["arms"]["value"]["gain"],
                  "difference from uncertainty",v["delta"]["value-uncertain_count"]["tp"],flush=True)
    return report,fitted


def run(verify):
    off,delta,counts,_=archive()
    base=read(OUT/"pixel.json")
    path=OUT/"pixel_models.npz"
    check(base["code"]==digest(Path(__file__).with_name("round11_i1_pixel.py"))
          and base["models"]==digest(path) and base["source"]==digest(OUT/"pixel_counts.json")
          and base["arms"]==list(ARMS),"Changed pixel base")
    report=dict(code=digest(Path(__file__)),design=digest(OUT/"value_design.json"),
                pixel=digest(OUT/"pixel.json"),seed=SEED,draws=DRAWS,pool=POOL,
                columns=list(RULES),profiles={})
    data={}
    with np.load(path,allow_pickle=False) as z:
        for j,source in enumerate(load()):
            result,fitted=profile(j,source,off,delta,counts,z)
            report["profiles"][source[0]]=result
            data.update(fitted)
    dest=OUT/"value.npz"
    if verify:
        with np.load(dest,allow_pickle=False) as z:
            same(data,dict(z))
    else:
        with dest.open("xb") as stream:
            np.savez_compressed(stream,**data)
    report["tables"]=digest(dest)
    if verify:
        same(report,read(OUT/"value.json"))
        print("PASS nested image allocation, utility tables, quotas, paired intervals and alarms")
    else:
        write(OUT/"value.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["score","verify"])
    run(parser.parse_args().stage=="verify")
