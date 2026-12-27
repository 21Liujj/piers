"""Matched histories x key positions. Generate all SPAN8 labels before any GT read."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image

from round13_indoor import ROOT, W, H, STAGE1, save, read, require, digest, layout, cost
from round13_fast import Head, Fast, ALL, GAP
from round13_transfer import manifest, sources as previous_sources

ARMS=["c2","c4","c2_index","c4_index"]
METHODS=["raw","macro","balanced"]
OUT=ROOT/"runs/round13/factor"


def spec(root,n):
    previous=root/"round13"
    transfer=previous/"transfer"
    indoor=previous/"indoor"
    keys=manifest()
    require(keys==read(transfer/"protocol.json")["rows"],"Mismatch in transfer inputs")
    rows=[r for r in keys if r["part"]=="heldout"]
    paths=[Path(__file__),Path(__file__).with_name("round13_fast.py"),transfer/"model.json",
           transfer/"decisions.json",indoor/"frozen.json"]
    fingerprints={**previous_sources(),**{p.name:digest(p) for p in paths}}
    require(read(transfer/"decisions.json")["model"]==fingerprints["model.json"],"Wrong model")
    require(cost("c4")==cost("c2")==cost("c4_index")== (12,768),"Cost mismatch")
    return dict(rows=rows,arms=ARMS,methods=METHODS,workers=n,checkpoint=STAGE1,
                sources=fingerprints,layouts={a:layout(a[:2]) for a in ARMS},
                primary="Raw global and seam mIoU: C4 minus C2 and C4 indexed minus C4. "
                       "Post hoc matched 2x2, equal windows, no retraining or threshold changes.",
                auxiliary="Fixed C4 indexed adapters transferred unchanged to the other three arms.",
                gap=GAP,seed=1234,bootstrap=10000)


class Factor(Fast):
    def circular(self,rgb,arm):
        # The base predict() supplies exactly the same tracing and auditing for
        # both directions. The coordinate switch is orthogonal to the layout.
        self.indexed=self.want_index
        self.head=self.decide
        return super().circular(rgb,arm)

    def decide(self,prob):
        raw=prob.argmax(0).byte().cpu().numpy()
        self.stack=np.stack([raw,*[self.heads[k](prob) for k in METHODS[1:]]])
        return raw

    def evaluate(self,x,a):
        self.want_index=a.endswith("_index")
        self.predict(x,a[:2])
        require(self.indexed==self.want_index,"Index switch failed")
        return self.stack


def worker(job):
    rows,images,weights=job
    transfer=OUT.parent/"transfer"
    indoor=OUT.parent/"indoor"
    refs={r["key"]:r["sha"] for r in read(transfer/"decisions.json")["records"]}
    old={r["key"]:r["sha"] for r in read(indoor/"frozen.json")["records"]}
    model=Factor(weights)
    model.setup(read(transfer/"model.json")["params"])
    saved=[]
    for j,r in enumerate(rows):
        k=r["key"]
        f=images/(k+".png")
        require(digest(f)==r["rgb"],"Input image mismatch")
        with Image.open(f) as img:
            require(img.size==(W,H),"Native dimensions")
            x=np.asarray(img.convert("RGB"))
        pred=np.stack([model.evaluate(x,a) for a in ARMS])
        require(pred.shape==(4,3,H,W) and pred.dtype==np.uint8,"Class map dimensions")
        d=transfer/"decisions"/(k+".npz")
        require(digest(d)==refs[k],"Prior calibrated decision mismatch")
        with np.load(d,allow_pickle=False) as f:
            prior=f["pred"][[ALL.index("c4_index_"+m) for m in METHODS]]
        require(np.array_equal(pred[-1],prior),"C4 indexed drift "+k)
        if k in old:
            ref=indoor/(k+".npz")
            require(digest(ref)==old[k],"Old input drift")
            with np.load(ref,allow_pickle=False) as z:
                for i in (0,1,3):
                    require(np.array_equal(pred[i,0],z[ARMS[i]]),"Prior raw class map "+k)
        path=OUT/(k+".npz")
        with path.open("xb") as out:
            np.savez_compressed(out,pred=pred)
        saved.append(dict(key=k,sha=digest(path)))
        if j%5==0:
            print("matched predictions",k,j+1,len(rows),flush=True)
    return saved


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--images",type=Path,required=True)
    p.add_argument("--workers",type=int,choices=range(1,13),default=7)
    args=p.parse_args()
    protocol=spec(ROOT/"runs",args.workers)
    require(digest(args.weights)==STAGE1,"Expected SPAN8 stage one")
    OUT.mkdir(parents=True,exist_ok=False)
    save(OUT/"protocol.json",protocol)
    rows=protocol["rows"]
    jobs=[(rows[i::args.workers],args.images,args.weights) for i in range(args.workers)]
    with ProcessPoolExecutor(args.workers) as pool:
        entries={r["key"]:r for batch in pool.map(worker,jobs) for r in batch}
    require(len(entries)==len(rows)==373,"Cohort mismatch")
    save(OUT/"frozen.json",dict(protocol=digest(OUT/"protocol.json"),
                                 records=[entries[r["key"]] for r in rows]))
    print("Frozen",len(rows),"images,",len(ARMS)*12*len(rows),"windows")
