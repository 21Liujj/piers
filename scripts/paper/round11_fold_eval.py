"""Image-only folded semantic decoder. Freeze before examining label counts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from round11_active import ROOT, digest, manifest, require
from round11_lite import Stream, architecture, plan, count, save

OUT = ROOT/"runs/round11/fold"
ARMS = ["fp18","bf18","bf10"]
SOURCES = ["round11_fold_eval.py","round11_fold.py","round11_lite.py"]


def sources():
    return {name:digest(Path(__file__).with_name(name)) for name in SOURCES}


def worker(job):
    from round11_fold import fold_model
    rows,out=job
    obj=Stream()
    obj.model.eval()
    report=fold_model(obj.model)
    require(obj.model is obj.engine.model,"Engine mismatch")
    predictions={}
    records=[]
    for mode in ("fp","bf"):
        if mode=="bf":
            obj.set_precision("bf")
        report[mode]=architecture(obj.model)
        for j,r in enumerate(rows):
            k=r["key"]
            path=Path(r["path"])
            require(digest(path)==r["rgb"] and obj.engine.checkpoint_sha256==r["checkpoint"],k)
            if mode=="fp":
                predictions[k]=obj.run(path,18)
            else:
                logits=dict(fp18=predictions.pop(k),bf18=obj.run(path,18),bf10=obj.run(path,10))
                dest=out/(k+".npz")
                with dest.open("xb") as f:
                    np.savez_compressed(f,**logits)
                records.append(dict(key=k,sha=digest(dest),calls=46,tokens=2*count(18)+count(10)))
            if j%5==0:
                print("fold",mode,k,j+1,len(rows),flush=True)
    return report,records


def infer(n):
    rows=manifest(ROOT/"runs/round10")
    require(1<=n<=len(rows),"Worker count")
    out=OUT
    out.mkdir(exist_ok=False,parents=True)
    save(out/"protocol.json",dict(sources=sources(),rows=rows,arms=ARMS,workers=n,
         seed=1234,bootstrap=10000,windows={str(k):plan(k) for k in (10,18)},
         primary="Fold minus original Stream for matched precision and window budget. "
                 "Paired full mIoU and raw label change per cohort. Secondary R10 line and ring_taper.",
         scope="No training or labels. Fold FP32 eval decoder before BF16 conversion."))
    with ProcessPoolExecutor(max_workers=n) as pool:
        outputs=list(pool.map(worker,[(rows[j::n],out) for j in range(n)]))
    info=outputs[0][0]
    require(all(report==info for report,_ in outputs),"Architecture differs between workers")
    records=[r for _,block in outputs for r in block]
    require(len(records)==len(rows) and {r["key"] for r in records}=={r["key"] for r in rows},
            "Incomplete fold predictions")
    save(out/"frozen.json",dict(protocol=digest(out/"protocol.json"),architecture=info,records=records))
    print("Frozen",len(records),info,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",nargs="?",default="infer",choices=["infer"])
    p.add_argument("--workers",type=int,default=4)
    infer(p.parse_args().workers)
