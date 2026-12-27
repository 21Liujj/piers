"""Cityscapes extraction for the R11 transfer assay.

Run on the research replica containing the fixed source snapshots.
Only the 60 original fit and 30 validation images (3 crops each) are used.
The calibration cities are excluded. No target-domain files are needed.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path

import numpy as np
from round11_i1_extract import ROOT, digest, read, check, features

CACHE = ROOT/"runs/study-cache"
SOURCE = ROOT/"runs/I1-reliable-20261107_1535/source_calibration"
ROI = slice(512,1536)


def one(job):
    from PIL import Image
    src,key,label,ev,expected=job
    check(Path(key).name==key and digest(ev)==expected,"Source evidence changed")
    with np.load(ev,allow_pickle=False) as z:
        text=z["independent"]
        base=z["base"]
    check(text.shape==(11,400,256) and base.shape==(400,2048) and base.max()<13,"Source geometry")
    # The ROI is fixed by sensor geometry and is independent of all labels.
    s=np.packbits(base[None]==np.arange(11)[:,None,None],axis=2)
    for a in (s,text):
        a[:,:,:64]=0
        a[:,:,192:]=0
    area,x=features(s,text)
    # Shift within the 1024-column source view for the negative control.
    rot=text.copy()
    rot[:,:,64:192]=np.roll(text[:,:,64:192],64,axis=2)
    x[:,-8:]=features(s,rot)[1][:,-16:-8]
    path=Path(label["calibration_GT13_path"])
    check("labels" in path.parts,"Unrecognized GT path")
    path=src.joinpath(*path.parts[path.parts.index("labels"):])
    check(path.resolve().is_relative_to((src/"labels"/label["role"]).resolve())
          and digest(path)==label["calibration_GT13_sha256"],"Source GT mismatch")
    y=np.asarray(Image.open(path))
    check(y.shape==base.shape and np.isin(y,[*range(13),255]).all(),"Label geometry")
    y=y[:,ROI].astype(np.int64)
    valid=y!=255
    hist=np.bincount(y[valid]*13+base[:,ROI][valid],minlength=169).reshape(13,13)
    tp=np.diag(hist)
    h=np.stack([tp,hist.sum(0)-tp,hist.sum(1)-tp])[:,:11]
    check(np.all(h[0]+h[1]<=area),"Bad source count")
    return x,area,h,[expected,digest(path)]


def run(src,cache,dest,workers):
    rows=src/"manifests/source_all306.json"
    labs=src/"calibration_labels.json"
    manifest=read(rows)["images"]
    labels={d["image_id"]:d for d in read(labs)["images"]}
    check(len(manifest)==len(labels)==306,"Expected 306 crops")
    prior=cache/"verified.json"
    verify=read(prior)["sha256"] if prior.exists() else None
    jobs=[]
    groups={}
    records=[]
    for r in manifest:
        k=r["image_id"]
        part=r["split"]
        check(part in ("source-fit","source-validation"),"Unknown source split")
        role="validation" if part=="source-validation" else "fit"
        separate=role=="fit" and r["source_city"] in ("bochum","hamburg","ulm")
        group=r["source_RGB_sha256"]
        unique=(r["source_original_id"],role,separate)
        check(groups.setdefault(group,unique)==unique,"Cross-split leakage")
        if separate:
            continue
        t=labels[k]
        check(t["role"]==role and t["source_original_id"]==r["source_original_id"],"Cohort mismatch")
        evidence=cache/"evidence/source"/(k+".npz")
        expected=verify["source/"+k+".npz"] if verify is not None else digest(evidence)
        jobs.append((src,k,t,evidence,expected))
        records.append([k,group,role])
    check(len(groups)==102 and len(jobs)==270 and len({r[0] for r in records})==270,
          "Cohort counts")
    results=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j,record in enumerate(pool.map(one,jobs)):
            results.append(record)
            if j%30==0:
                print("source",j+1,len(jobs),flush=True)
    x,area,h,hashes=map(np.asarray,zip(*results))
    ids,group,role=map(np.asarray,zip(*records))
    for kind,n in (("fit",60),("validation",30)):
        u,count=np.unique(group[role==kind],return_counts=True)
        check(len(u)==n and np.all(count==3),"Source grouping")
    out=dest/"source.npz"
    dest.mkdir(exist_ok=True,parents=True)
    with out.open("xb") as f:
        np.savez_compressed(f,ids=ids,group=group,role=role,x=x,area=area,h=h,hashes=hashes)
    import json
    meta=dict(source=digest(out),images=digest(rows),labels=digest(labs),
              manifest=digest(prior) if verify is not None else None,extract=digest(Path(__file__)),
              semantic_evidence="class and geometry only",
              roi=[512,1536],fit=60,validation=30)
    with (dest/"source.json").open("x",encoding="utf8",newline="\n") as stream:
        json.dump(meta,stream,indent=2)
    print("Source complete",meta,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--cache",type=Path,default=CACHE)
    parser.add_argument("--dest",type=Path,default=ROOT/"runs/round11/i1")
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    run(args.source,args.cache,args.dest,args.workers)
