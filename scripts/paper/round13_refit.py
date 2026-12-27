"""Matched 104-image recalibration for each cell of the frozen indoor factorial."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image

from round13_factor import (ROOT, H, W, Factor, ARMS, METHODS, Head, read, save, STAGE1,
                            digest, require, manifest, spec as factor_spec)
from round13_transfer_score import (arrays, sample_index, encode, train, valid_hash,
                                    ARMS as TRAIN_NAMES)

OUT=ROOT/"runs/round13/refit"


def spec(root,n):
    factor=root/"round13/factor"
    base=read(factor/"protocol.json")
    require(base==factor_spec(root,base["workers"]),"Changed factorial")
    return dict(rows=base["rows"],arms=ARMS,methods=METHODS,workers=n,
        code=digest(Path(__file__)),train=digest(Path(__file__).with_name("round13_transfer_score.py")),
        factor=digest(factor/"frozen.json"),calibration=digest(factor.parent/"transfer/samples.npz"),
        checkpoint=STAGE1,seed=1234,bootstrap=10000,
        purpose="Exploratory control after observing a sign reversal with shared calibration. "
                "Use the same 104 images, pixels, optimizer, penalties and steps in all four cells. "
                "Reuse unchanged C4 indexed decisions. No model selection on the 373 images.")


class Sampler(Factor):
    def decide(self,prob):
        x=prob.reshape(8,-1)[:,self.ix].T.contiguous().cpu().numpy()
        self.stack=np.rint(-encode(x)*2048).astype(np.uint16)
        return prob.argmax(0).byte().cpu().numpy()


def pixels(r,images):
    f=images/(r["key"]+".png")
    require(digest(f)==r["rgb"],"RGB mismatch")
    with Image.open(f) as img:
        require(img.size==(W,H),"Image size")
        return np.asarray(img.convert("RGB"))


def sample(job):
    rows,images,weights=job
    model=Sampler(weights)
    model.t.backends.cuda.matmul.allow_tf32=False
    records={}
    for r in rows:
        k=r["key"]
        model.ix=model.t.as_tensor(sample_index(k),device="cuda")
        x=pixels(r,images)
        records[k]=np.stack([model.evaluate(x,a) for a in ARMS[:-1]])
    print("Sampled",len(rows),flush=True)
    return records


def fit(root):
    out=root/"round13/refit"
    base=arrays(out.parent/"transfer/samples.npz")
    z=arrays(out/"samples.npz")
    ids=[r["key"] for r in manifest() if r["part"]=="calib"]
    require(z["ids"].tolist()==base["ids"].tolist()==ids and
            z["x"].shape==(104,3,1024,8) and z["x"].dtype==np.uint16 and
            z["x"].max()<=33011,"Invalid posterior samples")
    x=np.concatenate([z["x"],base["x"][:,1:2]],axis=1)
    # The original training function expects two independent logits arrays.
    params={}
    for i in (0,2):
        pair=train(dict(x=x[:,i:i+2],y=base["y"]))
        for name,arm in zip(TRAIN_NAMES,ARMS[i:i+2]):
            params[arm]=pair[name]
    ref=read(out.parent/"transfer/model.json")["params"]["c4_index"]
    for k,v in ref.items():
        np.testing.assert_allclose(params["c4_index"][k],v,atol=1e-6,rtol=1e-6)
    params["c4_index"]=ref
    return params


def predict(job):
    rows,images,weights=job
    model=Factor(weights)
    model.t.backends.cuda.matmul.allow_tf32=False
    params=read(OUT/"model.json")["params"]
    heads={a:{m:Head(model.t,params[a],m) for m in METHODS[1:]} for a in ARMS[:-1]}
    f=OUT.parent/"factor"
    locked={r["key"]:r["sha"] for r in read(f/"frozen.json")["records"]}
    records=[]
    for j,r in enumerate(rows):
        k=r["key"]
        x=pixels(r,images)
        path=f/(k+".npz")
        require(digest(path)==locked[k],"Factorial reference mismatch")
        with np.load(path,allow_pickle=False) as z:
            pred=z["pred"]
        for i,a in enumerate(ARMS[:-1]):
            model.heads=heads[a]
            results=model.evaluate(x,a)
            require(np.array_equal(pred[i,0],results[0]),"Raw drift "+k)
            pred[i]=results
        file=OUT/(k+".npz")
        with file.open("xb") as s:
            np.savez_compressed(s,pred=pred)
        records.append(dict(key=k,sha=digest(file)))
        if j%10==0:
            print("Predicted",j+1,len(rows),flush=True)
    return records


def audit(root):
    out=root/"round13/refit"
    p=read(out/"protocol.json")
    model=read(out/"model.json")
    lock=read(out/"frozen.json")
    records=lock["records"]
    require(p==spec(root,p["workers"]) and model["protocol"]==digest(out/"protocol.json")
            and model["samples"]==digest(out/"samples.npz") and lock["model"]==digest(out/"model.json")
            and [r["key"] for r in records]==[r["key"] for r in p["rows"]]
            and len(records)==373 and all(valid_hash(r["sha"]) for r in records),"Invalid refit ledger")
    for a,vals in fit(root).items():
        for k,v in vals.items():
            np.testing.assert_allclose(model["params"][a][k],v,atol=1e-6,rtol=1e-6)
    return p,records


def run(args):
    root=ROOT/"runs"
    n=args.workers
    p=spec(root,n)
    require(digest(args.weights)==STAGE1,"Wrong model")
    OUT.mkdir(parents=True,exist_ok=False)
    save(OUT/"protocol.json",p)
    calib=[r for r in manifest() if r["part"]=="calib"]
    def jobs(rows):
        return [(rows[i::n],args.images,args.weights) for i in range(n)]
    with ProcessPoolExecutor(n) as pool:
        records={k:v for batch in pool.map(sample,jobs(calib)) for k,v in batch.items()}
    ids=[r["key"] for r in calib]
    with (OUT/"samples.npz").open("xb") as f:
        np.savez_compressed(f,ids=np.array(ids),x=np.stack([records[k] for k in ids]))
    params=fit(root)
    save(OUT/"model.json",dict(protocol=digest(OUT/"protocol.json"),
         samples=digest(OUT/"samples.npz"),params=params))
    print("Coefficients locked",flush=True)
    with ProcessPoolExecutor(n) as pool:
        rec={r["key"]:r for batch in pool.map(predict,jobs(p["rows"])) for r in batch}
    save(OUT/"frozen.json",dict(model=digest(OUT/"model.json"),
         records=[rec[r["key"]] for r in p["rows"]]))
    print("Frozen",len(rec),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images",type=Path,required=True)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--workers",type=int,choices=range(1,13),default=7)
    run(parser.parse_args())
