"""R11 cross-domain quality estimation. No native confidence in any arm.

python scripts/paper/round11_i1_transfer.py score
python scripts/paper/round11_i1_transfer.py verify
"""
import argparse
from round11_i1 import (OUT, NAMES, read, digest, check, DRAWS, SEED, np, RIDGE,
                        Path, write, same, descriptors, load, quality_model, contrast)

ARMS=("area_model","geometry","marginal","rotated","joint")


def source():
    meta=read(OUT/"source.json")
    path=OUT/"source.npz"
    check(meta["source"]==digest(path) and meta["roi"]==[512,1536]
          and meta["extract"]==digest(Path(__file__).with_name("round11_i1_source.py")),
          "Source snapshot changed")
    with np.load(path,allow_pickle=False) as z:
        x,area,h=z["x"],z["area"].astype(np.int64),z["h"]
        group,role=z["group"],z["role"]
        check(len(set(z["ids"]))==270 and z["hashes"].shape==(270,2)
              and x.shape==(270,11,44) and h.shape==(270,3,11) and h.min()>=0
              and np.all(h[:,0]+h[:,1]<=area) and np.allclose(np.log1p(area),x[:,:,0])
              and np.isfinite(x).all(),"Source layout")
    split={}
    for k,n in (("fit",60),("validation",30)):
        select=role==k
        u,count=np.unique(group[select],return_counts=True)
        check(len(u)==n and np.all(count==3),"Unexpected number of source views")
        split[k]=(x[select],area[select],h[select],group[select])
    check(len(set(group))==90,"Source originals reused")
    return split


def compare(train,test):
    u,a,h,_=train
    x,b,g,group=test
    tr=descriptors(u,u[:,:,:0])
    te=descriptors(x,x[:,:,:0])
    keep=a>=16
    valid=b>=16
    y=g[:,0]/g.sum(1).clip(1)
    models={}
    for arm in ARMS:
        # Neither features nor targets of the test domain enter standardization or fitting.
        models[arm],models["coef_"+arm]=quality_model(tr[arm][keep],h.transpose(0,2,1)[keep],te[arm])
    units,idx=np.unique(group,return_inverse=True)
    n=len(units)
    w=np.vstack([np.ones(n),np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),DRAWS)])
    w=w[:,idx]
    def mean(arr):
        return (w@(valid*arr).sum(1))/(w@valid.sum(1)).clip(1)
    rmse={name:100*np.sqrt(mean((models[name]-y)**2)) for name in ARMS}
    mae={name:100*mean(np.abs(models[name]-y)) for name in ARMS}
    record=dict(train=int(keep.sum()),test=int(valid.sum()),views=len(x),groups=n,
                rmse=contrast(rmse,ARMS),mae=contrast(mae,ARMS))
    return models,record


def run(verify):
    ids,x,a,_,h=load()
    d=source()
    for j,p in enumerate(NAMES):
        d[p]=(x[:,j],a[:,j],h[:,j],np.asarray(ids))
    result=dict(code=digest(Path(__file__)),source=digest(OUT/"source.json"),
                design=digest(OUT/"transfer_design.json"),target=digest(OUT/"protocol.json"),
                seed=SEED,draws=DRAWS,ridge=RIDGE,arms=list(ARMS),tests={})
    output={}
    for src,dst in (("fit","sparse"),("fit","dense"),("fit","validation"),("sparse","validation")):
        case=src+"_to_"+dst
        values,stats=compare(d[src],d[dst])
        result["tests"][case]=stats
        output.update({case+"_"+name:z for name,z in values.items()})
        print(case,stats["rmse"],flush=True)
    for name in ARMS:
        # One frozen Cityscapes model for all its evaluation domains.
        for test in ("dense","validation"):
            same(output["fit_to_sparse_coef_"+name],output["fit_to_"+test+"_coef_"+name])
    path=OUT/"transfer.npz"
    if verify:
        with np.load(path,allow_pickle=False) as z:
            same(output,dict(z))
    else:
        with path.open("xb") as stream:
            np.savez_compressed(stream,**output)
    result["predictions"]=digest(path)
    if verify:
        same(result,read(OUT/"transfer.json"))
        print("PASS R11 I1 cross-domain quality models and grouped intervals")
    else:
        write(OUT/"transfer.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["score","verify"])
    run(parser.parse_args().stage=="verify")
