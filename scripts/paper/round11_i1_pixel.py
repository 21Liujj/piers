"""Recompute all R11 native pixel comparisons using compact image-wise counts.

python scripts/paper/round11_i1_pixel.py score
python scripts/paper/round11_i1_pixel.py verify
"""
import argparse
from hashlib import sha256
import json

from round11_i1_local import (OUT, PRIOR, read, digest, check, folds, DRAWS, SEED, np, Path,
    NAMES, C, write, same, ci, ARMS as ORIGINAL, POOL, BUDGETS, load, metrics)
from round11_i1_pixel_extract import BANDS, STRIDE

ARMS=("unchanged","text_only","semantic","joint","raw_pixel","pixel_pair",
      "pixel_geometry","pixel_rotated","pixel_joint")
PAIRS=[("pixel_joint",x) for x in ARMS[:-1]]+[("pixel_geometry","unchanged"),
                                                 ("pixel_geometry","semantic")]


def archive():
    info=read(OUT/"pixel_counts.json")
    source=info["infer_protocol"]
    frozen=info["infer_frozen"]
    path=OUT/"pixel_counts.npz"
    check(info["code"]==digest(Path(__file__).with_name("round11_i1_pixel_extract.py"))
          and info["local"]==digest(OUT/"local_counts.json")
          and info["summary"]==digest(OUT/"confidence.json")
          and info["counts"]==digest(path) and info["bands"]==BANDS==8
          and info["labels"]==read(OUT/"local_counts.json")["index"]
          and source["code"]==digest(Path(__file__).with_name("round11_i1_pixel_infer.py"))
          and source["source"]==digest(PRIOR/"frozen.json")
          and source["dtype"]=="float16" and source["shape"]==[13,400,2048]
          and frozen["protocol"]==sha256(json.dumps(source,indent=2).encode()).hexdigest(),
          "Changed pixel replay evidence")
    ids=read(PRIOR/"protocol.json")["ids"]
    with np.load(path,allow_pickle=False) as z, np.load(OUT/"confidence.npz",allow_pickle=False) as cf:
        check(ids==z["ids"].tolist()==source["ids"]==cf["ids"].tolist() and
              z["profiles"].tolist()==list(NAMES)==source["profiles"]
              and digest(OUT/"confidence.npz")==read(OUT/"confidence.json")["confidence"],
              "Posterior order")
        off=z["offsets"]
        delta=z["delta"]
        counts=z["rows"]
        drift=z["drift"]
        check(off.shape==(201,) and off[0]==0 and (np.diff(off)>0).all()
              and len(counts)==off[-1]==info["rows"]==len(delta) and counts.shape[1]==4
              and delta.min()>0 and z["layout"].shape==drift.shape==(200,)
              and 0<=drift.min()<=drift.max()==info["max_drift"] and counts.min()>=0
              and np.all(counts[:,0]>=counts[:,1]) and np.all(counts[:,1]>=counts[:,2]+counts[:,3]),
              "Bad profile histogram")
        summary={}
        for j,p in enumerate(NAMES):
            rec=frozen["records"][p]
            check([r["key"] for r in rec]==ids and
                  [r["source"] for r in rec]==cf["audits"][:,j].tolist() and
                  [r["calls"] for r in rec]==cf["calls"][:,j].tolist()
                  and len({r["checkpoint"] for r in rec})==1,"View or checkpoint changed")
            changed=np.asarray([r["changed"] for r in rec])
            diff=drift[j*100:(j+1)*100]
            summary[p]=dict(calls=int(cf["calls"][:,j].sum()),changed_pixels=int(changed.sum()),
                            changed_count_disagreements=int((changed!=cf["changed_pixels"][:,j]).sum()),
                            nonidentical_summaries=int((diff>0).sum()),max_abs_drift=float(diff.max()))
    return off,delta,counts,summary


def expand(j,old,off,delta,counts):
    q=100*j
    keys=np.concatenate([np.cumsum(delta[a:b])-1 for a,b in zip(off[q:q+100],off[q+1:q+101])])
    rows=counts[off[q]:off[q+100]].astype(np.int64)
    owner=np.repeat(np.arange(100),np.diff(off)[q:q+100])
    sig,extra=np.divmod(keys,STRIDE)
    change=np.r_[0,1+np.flatnonzero((np.diff(sig)!=0)|(np.diff(owner)!=0))]
    check(np.array_equal(owner[change],old[1]) and np.array_equal(sig[change],old[2])
          and np.array_equal(np.add.reduceat(rows,change,axis=0),old[3]),
          "Posterior counts failed to recover the entire original contest ledger")
    pixel=extra//4
    direct=extra%4>=2
    uncertain=extra%2==1
    band=pixel//2
    check(np.all(~direct|(band>=4)) and np.all(direct|(band<=4))
          and np.all(~uncertain|((pixel%2==1)&(band>=2)&(band<=6)))
          and np.all(uncertain|((pixel%2==0)|(band<2)|(band>=6))),"Pixel conditioning")
    return owner,sig,rows,pixel,direct,uncertain


def fit(owner,pair,context,size,fold,rows):
    """Exact sign of the same smoothed fraction, avoiding rounding at a tie."""
    key=pair*size+context
    index=fold[owner]
    tables=[]
    for k in range(5):
        train=index!=k
        a,b=[np.bincount(key[train],weights=rows[train,i],minlength=C*C*size)
                 .reshape(C*C,size).astype(np.int64) for i in (2,3)]
        prior_a,prior_b=a.sum(0),b.sum(0)
        # Strict positivity of 2*theta-1 after clearing both denominators.
        check(int(a.sum()+b.sum()+POOL+2)<2**30,"Unexpected training mass")
        tables.append((a-b)*(prior_a+prior_b+2)+POOL*(prior_a-prior_b)>0)
    tables=np.stack(tables)
    return tables[index,pair,context],tables


def analyze(source,j,off,delta,counts,baseline,w):
    p,_,_,_,_,fold,original,area,keep=source
    owner,sig,rows,pixel,direct,uncertain=expand(j,source,off,delta,counts)
    pair=sig//(32*25)
    d,c=np.divmod(pair,C)
    geom=(sig//32)%25
    aligned=(sig//8)%4
    shifted=(sig//2)%4
    select=dict(unchanged=np.zeros(len(rows),bool),raw_pixel=direct,text_only=aligned==2)
    select["semantic"]=baseline[p+"_semantic"][fold[owner],pair,geom]>.5
    select["joint"]=baseline[p+"_joint"][fold[owner],pair,geom*4+aligned]>.5
    packed={}
    u=geom*16+pixel
    for arm,context,size in (("pixel_pair",pixel,16),("pixel_geometry",u,400),
                             ("pixel_rotated",u*4+shifted,1600),("pixel_joint",u*4+aligned,1600)):
        select[arm],table=fit(owner,pair,context,size,fold,rows)
        packed[p+"_"+arm]=np.packbits(table,axis=2)
    def total(cls,n):
        return np.bincount(owner*C+cls,weights=n,minlength=C*100).astype(np.int64).reshape(100,C)
    def aggregate(n):
        return np.bincount(owner,weights=n,minlength=100).astype(np.int64)
    report={}
    for cap in (30,20):
        g=keep[:,BUDGETS.index(cap)]
        active=g[owner,d]&g[owner,c]
        parent=baseline[p+"_"+str(cap)]
        base=parent[:,0]
        raw=g*area
        neg=original[:,0]+original[:,2]==0
        alarms=neg&(base[:,1]>=16)
        eligible=rows*active[:,None]
        valid=aggregate(eligible[:,1])
        low=aggregate(eligible[:,1]*uncertain)
        start=aggregate(eligible[:,3])
        low_start=aggregate(eligible[:,3]*uncertain)
        check((w@low).min()>0,"No ambiguous candidates")
        values={}
        cases={}
        frames=[]
        boundaries=[]
        for name in ARMS:
            n,v,a,b=(eligible*select[name][:,None]).T
            change=total(c,v)-total(d,v)
            gain=total(c,a)-total(d,b)
            newraw=raw+total(c,n)-total(d,n)
            h=base+np.stack([gain,change-gain,-gain],axis=1)
            check(h.min()>=0 and np.all(h[:,0]+h[:,1]<=newraw)
                  and np.array_equal(raw>=16,newraw>=16)
                  and np.array_equal(h[:,0]+h[:,2],base[:,0]+base[:,2])
                  and np.all((h[:,:2]-base[:,:2]).sum((1,2))==0),"Non-conserving exchange")
            if name in ORIGINAL:
                same(h,parent[:,ORIGINAL.index(name)])
            full=start+aggregate(a-b)
            piece=low_start+aggregate((a-b)*uncertain)
            check(np.all(full<=valid) and np.all(piece<=low) and np.all((piece>=0)&(full>=piece)),
                  "Boundary counts")
            frames.append(h)
            boundaries.append(np.stack([full,valid,piece,low],axis=1))
            z,_=metrics(h,w,True)
            active_alarms=neg&(h[:,1]>=16)
            z["boundary_accuracy"]=100*(w@full)/(w@valid)
            z["ambiguous_accuracy"]=100*(w@piece)/(w@low)
            values[name]=z
            cases[name]=dict(**{k:float(t[0]) for k,t in z.items()},
                 alarms=int(active_alarms.sum()),new_alarms=int((active_alarms&~alarms).sum()),
                 removed_alarms=int((alarms&~active_alarms).sum()),corrected=int(a.sum()),
                 damaged=int(b.sum()),valid_moved=int(v.sum()),raw_moved=int(n.sum()))
        label=p+"_"+str(cap)
        packed[label]=np.stack(frames,axis=1)
        packed[label+"_boundary"]=np.stack(boundaries,axis=1)
        diff={}
        for names in PAIRS:
            v,u=[values[k] for k in names]
            pair_diff={k:ci(v[k]-u[k]) for k in ("tp","fp","positive_iou","positive_recall",
                                    "mask11","negative_fpr","boundary_accuracy","ambiguous_accuracy")}
            pair_diff["relative_fp_reduction_percent"]=ci(100*(1-v["fp"]/u["fp"]))
            diff["-".join(names)]=pair_diff
        report[str(cap)]=dict(boundary=int(valid.sum()),ambiguous=int(low.sum()),
            alarms_raw=int((neg&(raw>=16)).sum()),arms=cases,delta=diff)
    return packed,report


def run(verify):
    off,delta,counts,summary=archive()
    path=OUT/"local_models.npz"
    local=read(OUT/"local.json")
    check(local["models"]==digest(path) and local["source"]==digest(OUT/"local_counts.json")
          and local["code"]==digest(Path(__file__).with_name("round11_i1_local.py")),
          "Local history changed")
    result=dict(code=digest(Path(__file__)),source=digest(OUT/"pixel_counts.json"),
                design=digest(OUT/"pixel_design.json"),local=digest(OUT/"local.json"),
                audit=summary,seed=SEED,draws=DRAWS,pool=POOL,arms=list(ARMS),profiles={})
    w=np.vstack([np.ones(100),np.random.default_rng(SEED).multinomial(100,np.full(100,.01),DRAWS)])
    output={}
    with np.load(path,allow_pickle=False) as old:
        for j,source in enumerate(load()):
            p=source[0]
            packed,r=analyze(source,j,off,delta,counts,old,w)
            output.update(packed)
            result["profiles"][p]=r
            for cap in ("30","20"):
                m=r[cap]["delta"]["pixel_joint-pixel_geometry"]
                print(p,cap,"TP",m["tp"],"boundary",m["boundary_accuracy"],
                      "ambiguous",m["ambiguous_accuracy"],flush=True)
    dest=OUT/"pixel_models.npz"
    if verify:
        with np.load(dest,allow_pickle=False) as z:
            same(output,dict(z))
    else:
        with dest.open("xb") as stream:
            np.savez_compressed(stream,**output)
    result["models"]=digest(dest)
    if verify:
        same(result,read(OUT/"pixel.json"))
        print("PASS pixel confidence, matched ledgers, fold decisions, alarms, TP/FP and paired intervals")
    else:
        write(OUT/"pixel.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["score","verify"])
    run(parser.parse_args().stage=="verify")
