"""Explore class-mask allocations. Exact subset search within a held-out fold."""
import argparse
from round11_i1_value import (OUT,read,digest,check,DRAWS,SEED,np,Path,C,write,same,ci,ARMS,
                              BUDGETS,load,metrics,archive,expand,collapse)

BITS=((np.arange(1<<C)[:,None]>>np.arange(C))&1).astype(float)
PAIRS=(BITS[:,:,None]*BITS[:,None,:]).reshape(len(BITS),-1)
SIZE=BITS.sum(1)


def solve(weights,adj,fold,q):
    # Each included vertex must participate in at least one selected edge.
    valid=np.stack([np.all((BITS@a>0)|(BITS==0),axis=1) for a in adj])
    value=weights@PAIRS.T
    subset=[]
    best=[]
    for k in range(C+1):
        score=np.where(valid&(SIZE==k),value,-np.inf)
        subset.append(score.argmax(1))
        best.append(score.max(1))
    best=np.stack(best,axis=1)
    choice=np.zeros(100,int)
    for f in range(5):
        ids=np.flatnonzero(fold==f)
        dp=np.full(q+1,-np.inf)
        dp[0]=0
        back=[]
        for i in ids:
            options=np.full((C+1,q+1),-np.inf)
            for k in range(C+1):
                options[k,k:]=dp[:q+1-k]+best[i,k]
            back.append(options.argmax(0))
            dp=options.max(0)
        check(np.isfinite(dp[q]),"Infeasible quota")
        left=q
        for i,b in zip(ids[::-1],back[::-1]):
            n=b[left]
            choice[i]=subset[n][i]
            left-=n
        check(left==0 and SIZE[choice[ids]].sum()==q and
              np.isclose(value[ids,choice[ids]].sum(),dp[q]),"Traceback")
    return choice


def compare(source,j,off,delta,counts,table,z,cap,q,w):
    p,_,_,_,_,fold,_,_,gates=source
    gate=gates[:,BUDGETS.index(cap)]
    owner,sig,rows,pixel,_,unc=expand(j,source,off,delta,counts)
    pair=sig//800
    u=((sig//32)%25)*16+pixel
    image,cls,ctx,flag,n=collapse(owner,pair,u,unc,rows[:,0])
    n=n*(gate[image,cls//C]&gate[image,cls%C])
    def edges(v):
        return np.bincount(image*C*C+cls,weights=v,minlength=100*C*C).reshape(100,-1)
    weights=dict(count=edges(n),uncertain=edges(n*flag),
                 value=edges(n*table[fold[image],cls,ctx]))
    a=weights["count"].reshape(100,C,C)>0
    adj=a|a.transpose(0,2,1)
    policy={k:solve(t,adj,fold,q) for k,t in weights.items()}
    old=z[p+"_pixel_geometry"]
    new=z[p+"_pixel_joint"]
    d,c=np.divmod(pair,C)
    index=fold[owner]
    x=np.unpackbits(old,axis=2)[index,pair,u].astype(int)
    y=np.unpackbits(new,axis=2)[index,pair,u*4+(sig//8)%4].astype(int)
    change=(y-x)*(gate[owner,d]&gate[owner,c])
    oracle=np.bincount(owner*C*C+pair,weights=change*(rows[:,2]-rows[:,3]),
                       minlength=100*C*C).reshape(100,-1)
    policy["oracle"]=solve(oracle,adj,fold,q)
    base=z[p+"_"+str(cap)]
    before=base[:,ARMS.index("pixel_geometry")]
    policy["no_extra"]=np.zeros(100,int)
    policy["all_extra"]=np.full(100,len(BITS)-1)
    def by(cls,v):
        return np.bincount(owner*C+cls,weights=v,minlength=100*C).reshape(100,C).astype(np.int64)
    outcomes={}
    cases={}
    neg=before[:,0]+before[:,2]==0
    alarm=neg&(before[:,1]>=16)
    for name,pick in policy.items():
        used=PAIRS[pick[owner],pair]*change
        tp=by(c,used*rows[:,2])-by(d,used*rows[:,3])
        area=by(c,used*rows[:,1])-by(d,used*rows[:,1])
        h=before+np.stack([tp,area-tp,-tp],1)
        check(h.min()>=0 and np.all(area.sum(1)==0) and
              tp.sum()==(oracle*PAIRS[pick]).sum(),"Exchange ledger")
        if name=="all_extra":
            same(h,base[:,ARMS.index("pixel_joint")])
        v,_=metrics(h,w,True)
        outcomes[name]=v
        cases[name]=dict(gain=int(tp.sum()),changed_alarms=int(((neg&(h[:,1]>=16))!=alarm).sum()),
            **{k:float(v[k][0]) for k in ("tp","fp","positive_recall","mask11","negative_fpr")})
    check(cases["oracle"]["gain"]>=max(cases[k]["gain"] for k in weights),"Oracle")
    diff={k:ci(outcomes["value"]["tp"]-v["tp"]) for k,v in outcomes.items() if k!="value"}
    return dict(arms=cases,value_minus=diff,mask_codes={k:t.tolist() for k,t in policy.items()})


def run(verify):
    design=read(OUT/"value.json")
    check(design["tables"]==digest(OUT/"value.npz") and design["pixel"]==digest(OUT/"pixel.json")
          and read(OUT/"pixel.json")["models"]==digest(OUT/"pixel_models.npz"),"Previous models")
    result=dict(design=digest(OUT/"graph_design.json"),code=digest(Path(__file__)),
                source=digest(OUT/"value.json"),draws=DRAWS,seed=SEED,profiles={})
    off,delta,counts,_=archive()
    w=np.vstack([np.ones(100),np.random.default_rng(SEED).multinomial(100,np.full(100,.01),DRAWS)])
    with np.load(OUT/"value.npz") as f,np.load(OUT/"pixel_models.npz") as z:
        for j,source in enumerate(load()):
            p=source[0]
            a=result["profiles"][p]={}
            for cap in (30,20):
                for q in (55,110):
                    r=compare(source,j,off,delta,counts,f[p+"_tables"],z,cap,q,w)
                    a[str(cap)+"_"+str(q)]=r
                    print(p,cap,q,r["arms"]["value"]["gain"],r["value_minus"]["uncertain"],flush=True)
    if verify:
        same(result,read(OUT/"graph.json"))
        print("PASS exact class allocation and held-out recovery")
    else:
        write(OUT/"graph.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["score","verify"])
    run(parser.parse_args().stage=="verify")
