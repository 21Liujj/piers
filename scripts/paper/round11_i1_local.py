"""Fit and replay local class-pair decisions from aggregated contest counts.

python scripts/paper/round11_i1_local.py score
python scripts/paper/round11_i1_local.py verify
"""
import argparse
from round11_i1 import (ROOT, OUT, NAMES, PRIOR, read, digest, check, folds, DRAWS, SEED, np,
                        Path, write, same, ci)
from round11_i1_local_extract import C,STATES,TILES
from round10_risk import ARMS as OLD, NAMES as POLICIES, BUDGETS, decisions, reference
from round9_i1 import metrics

RISK=ROOT/"results/round10/risk"
ARMS=("unchanged","majority","text_only","semantic","rotated","joint",
      "context_oracle","tile_oracle","pixel_oracle")
POOL=256


def load():
    meta=read(OUT/"local_counts.json")
    path=OUT/"local_counts.npz"
    features=read(OUT/"features.json")
    ids=read(PRIOR/"protocol.json")["ids"]
    check(meta["states"]==STATES and meta["tiles"]==TILES and
          meta["code"]==digest(Path(__file__).with_name("round11_i1_local_extract.py")) and
          meta["source"]==digest(PRIOR/"frozen.json") and meta["counts"]==digest(path),
          "Local archive")
    with np.load(path,allow_pickle=False) as z:
        hashes=z["hashes"]
        off=z["offsets"]
        check(z["ids"].tolist()==features["ids"]==ids and z["profiles"].tolist()==list(NAMES)
              and hashes.shape==(200,3) and off.shape==(201,) and off[0]==0 and
              np.all(np.diff(off)>0) and meta["shape"]==[200,off[-1]]
              and z["sig"].shape==(off[-1],) and z["rows"].shape==z["oracle"].shape==(off[-1],4)
              and z["area"].shape==(200,C) and z["h"].shape==(200,3,C),"Local shape")
        check(hashes[:,1].tolist()==[v["independent"] for v in features["evidence"]]*2
              and np.array_equal(hashes[:100,2],hashes[100:,2]),"Text or GT mismatch")
        groups=[]
        fold=folds(ids)
        for j,p in enumerate(NAMES):
            q=slice(j*100,j*100+100)
            r=slice(off[q.start],off[q.stop])
            h=reference(PRIOR,p,ids)
            k=OLD.index("projection_limited")
            check(np.array_equal(h[:,k],z["h"][q]) and
                  read(PRIOR/p/"score/metrics.json")["scorer"]==meta["index"],"R9 source mismatch")
            f=RISK/(p+"_gates.npz")
            check(digest(f)==read(RISK/"frozen.json")["records"][p]["gates"],"R10 gates")
            with np.load(f,allow_pickle=False) as old:
                area=old["area"]
                keep,cal=decisions(area,h,fold)
                check(np.array_equal(area[:,k],z["area"][q]) and old["ids"].tolist()==ids
                      and np.array_equal(keep,old["keep"]) and np.array_equal(cal,old["calibration"]),
                      "Gates or areas changed")
            owner=np.repeat(np.arange(100),np.diff(off)[q])
            sig=z["sig"][r].astype(np.int64)
            rows=z["rows"][r].astype(np.int64)
            upper=z["oracle"][r].astype(np.int64)
            check(np.all(np.diff(owner*STATES+sig)>0) and sig.min()>=0 and sig.max()<STATES,
                  "Invalid grouping")
            for a in (rows,upper,rows-upper):
                check(a.min()>=0 and np.all(a[:,0]>=a[:,1]) and np.all(a[:,1]>=a[:,2]+a[:,3]),
                      "Contest outcomes")
            check(np.all(upper[:,2]-upper[:,3]>=(rows[:,2]-rows[:,3]).clip(0)),
                  "Tile upper bound")
            groups.append((p,owner,sig,rows,upper,fold,h[:,k],area[:,k],keep[:,:,POLICIES.index("projected")]))
    return groups


def learned(owner,pair,context,fold,rows):
    """Empirical pooling. Image-fold assignment precedes any gate at test time."""
    post=[]
    picks=np.zeros(len(owner),bool)
    key=pair*100+context
    for k in range(5):
        test=fold[owner]==k
        train=~test
        a,b=[np.bincount(key[train],weights=rows[train,i],minlength=C*C*100).reshape(C*C,100)
             for i in (2,3)]
        prior=(a.sum(0)+1)/((a+b).sum(0)+2)
        theta=(a+POOL*prior)/(a+b+POOL)
        picks[test]=theta[pair[test],context[test]]>.5
        post.append(theta)
    return picks,np.stack(post)


def evaluate(owner,sig,rows,upper,fold,orig,area,gate,w):
    majority=sig%2==1
    rotated=(sig//2)%4
    real=(sig//8)%4
    geom=(sig//32)%25
    pair=sig//(32*25)
    d,c=pair//C,pair%C
    def total(cls,n):
        return np.bincount(owner*C+cls,weights=n,minlength=100*C).astype(np.int64).reshape(100,C)
    departures=total(d,rows[:,0])
    check(np.all(d!=c) and np.all(area[owner,c]>=16)
          and np.all((departures==0)|(area-departures>=16))
          and np.all(total(d,rows[:,3])<=orig[:,0])
          and np.all(total(c,rows[:,2])<=orig[:,2]),"Possible movements")
    apply=gate[owner,d]&gate[owner,c]
    base=orig.copy()
    base[:,2]+=base[:,0]*~gate
    base[:,:2]*=gate[:,None]
    raw=area*gate
    eligible=raw>=16
    pos=base[:,0]+base[:,2]>0
    alarm=(~pos)&(base[:,0]+base[:,1]>=16)
    picks={"unchanged":np.zeros(len(owner),bool),"majority":majority,"text_only":real==2,
           "context_oracle":rows[:,2]>rows[:,3]}
    models={}
    for arm,x in (("semantic",geom),("rotated",geom*4+rotated),("joint",geom*4+real)):
        picks[arm],models[arm]=learned(owner,pair,x,fold,rows)
    cases={}
    samples={}
    outputs=[]
    audit={}
    for name in ARMS:
        if name=="tile_oracle":
            action=upper
        elif name=="pixel_oracle":
            action=np.column_stack([rows[:,2],rows[:,2],rows[:,2],np.zeros(len(rows),np.int64)])
        else:
            action=rows*picks[name][:,None]
        action=action*apply[:,None]
        n,v,g,l=action.T
        new_raw=raw-total(d,n)+total(c,n)
        delta=total(c,g)-total(d,l)
        change=total(c,v)-total(d,v)
        h=base+np.stack([delta,change-delta,-delta],axis=1)
        check(h.min()>=0 and np.all(h[:,0]+h[:,1]<=new_raw)
              and np.array_equal(new_raw>=16,eligible)
              and np.all((h[:,:2]-base[:,:2]).sum((1,2))==0)
              and np.array_equal(h[:,0]+h[:,2],base[:,0]+base[:,2])
              and np.all(delta.sum(1)==total(c,g-l).sum(1)),"Mass conservation")
        outputs.append(h)
        vals,more=metrics(h,w,True)
        actual=(~pos)&(h[:,0]+h[:,1]>=16)
        cases[name]=dict(**{k:float(z[0]) for k,z in vals.items()},
                         alarms=more["negative_fp16"],new_alarms=int((actual&~alarm).sum()),
                         removed_alarms=int((alarm&~actual).sum()),raw_moved=int(n.sum()),
                         valid_moved=int(v.sum()),fixed=int(g.sum()),broken=int(l.sum()),
                         neutral=int((v-g-l).sum()))
        samples[name]=vals
        audit[name]=[action[real==i].sum(0).tolist() for i in range(4)]
    check(all(np.all(samples["tile_oracle"]["tp"]>=samples[k]["tp"]) for k in ARMS[:-2])
          and np.all(samples["pixel_oracle"]["tp"]>=samples["tile_oracle"]["tp"]),
          "Inconsistent gain ceiling")
    pairs=[(k,"unchanged") for k in ARMS[1:]]+[("joint",k) for k in ARMS[1:5]]
    deltas={a+"-"+b:{k:ci(samples[a][k]-samples[b][k]) for k in
            ("tp","fp","mask11","positive_iou","positive_recall","negative_fpr","precision","recall")}
            for a,b in pairs}
    report=dict(arms=cases,delta=deltas,eligible=rows[apply].sum(0).tolist(),
                queries=int(eligible.sum()),raw_alarms=int((eligible&~pos).sum()),text_audit=audit)
    return report,dict(**models,counts=np.stack(outputs,axis=1))


def run(verify):
    result=dict(code=digest(Path(__file__)),source=digest(OUT/"local_counts.json"),
        design=digest(OUT/"local_design.json"),bootstrap=DRAWS,seed=SEED,
        profile_source=digest(RISK/"frozen.json"),arms=list(ARMS),pool=POOL,profiles={})
    w=np.vstack([np.ones(100),np.random.default_rng(SEED).multinomial(100,np.full(100,.01),DRAWS)])
    arrays={}
    for p,*args,keep in load():
        profile=result["profiles"][p]={}
        for budget in (30,20):
            summary,archive=evaluate(*args,keep[:,BUDGETS.index(budget)],w)
            profile[str(budget)]=summary
            arrays[p+"_"+str(budget)]=archive.pop("counts")
            for name,v in archive.items():
                key=p+"_"+name
                if key in arrays:
                    same(v,arrays[key])
                arrays[key]=v
            print(p,budget,"TP joint vs semantic",summary["delta"]["joint-semantic"]["tp"],
                  "vs unchanged",summary["delta"]["joint-unchanged"]["tp"],flush=True)
    path=OUT/"local_models.npz"
    if verify:
        with np.load(path,allow_pickle=False) as z:
            same(arrays,dict(z))
    else:
        with path.open("xb") as stream:
            np.savez_compressed(stream,**arrays)
    result["models"]=digest(path)
    if verify:
        same(result,read(OUT/"local.json"))
        print("PASS local exchange decisions, conservation, counts, intervals and ceilings")
    else:
        write(OUT/"local.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["score","verify"])
    run(parser.parse_args().stage=="verify")
