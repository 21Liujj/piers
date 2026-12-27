"""Matched 18, 19, 20 windows and exact pixel corrections. No labels before freeze."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from hashlib import sha256
from pathlib import Path
import numpy as np
from PIL import Image
from round16_extra import ROOT, OUT, ARMS, spec, save, require, digest, read
from round16_labels import jobs

PAIRS=[(1,0),(2,0),(2,1)]


def inputs(root,raw):
    folder=root/"round16/extra"
    v=root/"round16/visual"
    p=spec(root)
    lock=read(folder/"frozen.json")
    require(read(folder/"protocol.json")==p and digest(folder/"protocol.json")==lock["protocol"],"Freeze")
    refs,meta=jobs(v,raw)
    rec=lock["records"]
    require(len(rec)==len(refs)==266,"Count")
    for r,t in zip(rec,refs):
        a,b=r["plan"]
        require(r["key"]==t[0] and r["sha"][0]==t[1][1] and r["extra_tokens"]==[1024,1024]
                and a in p["candidates"] and b in p["candidates"] and abs(a-b)>=128,"Window audit")
    return list(zip(rec,refs)),dict(ids=meta["ids"],part=meta["part"],arms=ARMS,
                                   gt_sha=meta["gt_sha"],groups=meta["groups"])


def score_image(task):
    row,(k,_,v,file,expected,h,mapping)=task
    masks=[]
    for a,sha in zip(ARMS,row["sha"]):
        y=np.load((v if a=="s18" else OUT)/a/(k+".npy"),allow_pickle=False)
        require(y.shape==(400,2048) and y.dtype==np.uint8 and y.max()<13 and
                sha256(y.tobytes()).hexdigest()==sha,"Prediction changed")
        masks.append(y[np.arange(h)*400//h])
    data=file.read_bytes()
    require(sha256(data).hexdigest()==expected,"Label drift")
    with Image.open(BytesIO(data)) as f:
        labels=np.asarray(f)
    lut=np.full(256,255,np.uint8)
    lut[:len(mapping)]=mapping
    gt=lut[labels]
    valid=gt<13
    seam=np.minimum(np.arange(2048),2047-np.arange(2048))<128
    mat=[]
    for region in (valid,valid&seam):
        index=gt[region].astype(np.int32)*13
        mat.append([np.bincount(index+y[region],minlength=169).reshape(13,13) for y in masks])
    transitions=[]
    for i,j in PAIRS:
        a,b=masks[i],masks[j]
        changed=valid&(a!=b)
        transitions.append([np.count_nonzero(changed&(a==gt)),np.count_nonzero(changed&(b==gt)),
                            np.count_nonzero(changed&(a!=gt)&(b!=gt))])
    return mat,transitions


def extract(n,data):
    todo,meta=inputs(ROOT/"runs",data)
    with ProcessPoolExecutor(n) as pool:
        m,t=zip(*pool.map(score_image,todo))
    with (OUT/"paired.npz").open("xb") as f:
        np.savez_compressed(f,hist=np.stack(m),transitions=np.stack(t),code=digest(Path(__file__)),**meta)
    print("PASS",np.shape(m),flush=True)


def evaluate(mode):
    from round16_score import weights, interval, compare
    base=ROOT/"results"
    dest=base/"round16/extra"
    todo,meta=inputs(base,Path("."))
    with np.load(dest/"paired.npz",allow_pickle=False) as z, \
         np.load(dest.parent/"visual/paired.npz",allow_pickle=False) as full, \
         np.load(dest.parent/"visual/seam.npz",allow_pickle=False) as edge:
        require(z["code"].item()==digest(Path(__file__)) and all(np.array_equal(z[k],x) for k,x in meta.items()),"Archive")
        h=z["hist"]
        t=z["transitions"]
        require(h.shape==(266,2,3,13,13) and t.shape==(266,3,3) and t.min()>=0 and h.min()>=0
                and np.all(h[:,0]>=h[:,1]) and np.all(h.sum(4)==h[:,:,:1].sum(4))
                and np.array_equal(h[:,0,0],full["hist"][:,1]) and np.array_equal(h[:,1,0],edge["hist"][:,1]),
                "Different reference or truth")
        d18=full["hist"][:,0]
    correct=h[:,0].trace(axis1=2,axis2=3)
    for j,(a,b) in enumerate(PAIRS):
        require(np.array_equal(correct[:,a]-correct[:,b],t[:,j,0]-t[:,j,1]),"Incorrect net change")
    result=dict(digest=digest(dest/"paired.npz"),parts={})
    for name in ("dense","syn","replica"):
        take=np.array(meta["part"])==name
        w=weights(int(take.sum()))
        out={}
        for region,values in [("full",h[:,0]),("seam",h[:,1]),("interior",h[:,0]-h[:,1])]:
            def calc(x):
                x=x[take]
                tp=x.diagonal(axis1=1,axis2=2)
                return (100*(w@tp)/(w@(x.sum(1)+x.sum(2)-tp)).clip(1)).mean(1)
            series=[calc(values[:,i]) for i in range(3)]
            contrasts={ARMS[i]+"-"+ARMS[j]:interval(series[i]-series[j]) for i,j in PAIRS}
            if region=="full":
                contrasts["s20-d18"]=interval(series[2]-calc(d18))
                out["changes"]={ARMS[i]+"-"+ARMS[j]:t[take,k].sum(0).tolist() for k,(i,j) in enumerate(PAIRS)}
                out["images"]={ARMS[i]+"-"+ARMS[j]:[int((correct[take,i]>correct[take,j]).sum()),
                    int((correct[take,i]<correct[take,j]).sum())] for i,j in PAIRS}
            out[region]=dict(miou=dict(zip(ARMS,[float(x[0]) for x in series])),delta_pp=contrasts)
        result["parts"][name]=out
        print(name,out["full"],out["changes"])
    if mode=="score":
        save(dest/"metrics.json",result)
    else:
        require(compare(result,read(dest/"metrics.json")),"Metrics changed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["extract","score","verify"])
    p.add_argument("--data",type=Path,default=ROOT.parent/"data")
    p.add_argument("--workers",type=int,default=5)
    a=p.parse_args()
    if a.mode=="extract":
        extract(a.workers,a.data)
    else:
        evaluate(a.mode)
