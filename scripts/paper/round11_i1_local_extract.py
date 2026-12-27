"""Local pair contests. Offline GT is read only after constructing the candidate ledger.

python scripts/paper/round11_i1_local_extract.py --workers 4
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path

import numpy as np
from round11_i1_extract import ROOT, CACHE, R9, NAMES, read, check, digest

SCORER=ROOT.parent/"piers-main/runs/DENSEPASS-PAIRED-COMPLETE-V3-20261109-r1/SCORER_ONLY_INDEX.json"
OUT=ROOT/"runs/round11/i1"
C=11
STATES=C*C*25*4*4*2
TILES=25*128


def vote(mask,r):
    import cv2
    p=np.pad(mask.astype(np.uint8),((0,0),(r,r)),mode="wrap")
    z=cv2.boxFilter(p,cv2.CV_16U,(2*r+1,2*r+1),normalize=False,borderType=cv2.BORDER_CONSTANT)
    return z[:,r:-r]


def candidates(masks,text):
    """No gates or annotations are available here. Preserve raw alarm membership."""
    check(masks.shape==text.shape==(C,400,2048) and masks.sum(0).max()<=1,"Mask layout")
    donor=np.full(masks.shape[1:],C,np.uint8)
    dest=np.zeros_like(donor)
    small,big,alt_small,alt_big=np.zeros((4,*donor.shape),np.uint16)
    area=masks.sum((1,2)).astype(np.int64)
    for i,m in enumerate(masks):
        s,b=vote(m,2),vote(m,8)
        donor[m]=i
        small[m],big[m]=s[m],b[m]
        win=~m&(b>alt_big)
        dest[win]=i
        alt_big[win],alt_small[win]=b[win],s[win]
    y,x=np.where((donor<C)&(alt_big>0))
    d,c=donor[y,x].astype(np.int64),dest[y,x].astype(np.int64)
    allow=area-np.bincount(d,minlength=C)>=16
    pos=allow[d]&(area[c]>=16)
    y,x,d,c=(v[pos] for v in (y,x,d,c))
    def band(a,b):
        a,b=a[y,x],b[y,x]
        check(b.min()>=1,"Incumbent must vote for itself")
        return (5*a//(a+b)).astype(np.int64)
    def pair(xx):
        return (2*text[c,y,xx]+text[d,y,xx]).astype(np.int64)
    geom=5*band(alt_small,small)+band(alt_big,big)
    maj=alt_big[y,x]>big[y,x]
    code=((((d*C+c)*25+geom)*4+pair(x))*4+pair((x+1024)%2048))*2+maj
    check(np.all(d!=c) and 0<=code.min() and code.max()<STATES,"Invalid contest")
    return area,y,x,d,c,code


def ledger(y,x,d,c,code,gt):
    """Group observed transitions. A fine oracle may choose each tile-context separately."""
    label=gt[y,x]
    tile=(y//16)*128+x//16
    unique,idx=np.unique(code*TILES+tile,return_inverse=True)
    idx=idx.reshape(-1)
    raw,valid,gain,loss=parts=[np.bincount(idx[m],minlength=len(unique))
                              for m in (np.ones(len(idx),bool),label!=255,label==c,label==d)]
    check(np.all(gain+loss<=valid) and np.all(valid<=raw),"Outcome partition")
    signature,groups=np.unique(unique//TILES,return_inverse=True)
    win=gain>loss
    def collect(take):
        return np.column_stack([np.bincount(groups[take],weights=a[take],minlength=len(signature))
                                for a in parts]).astype(np.int32)
    rows=collect(np.ones_like(win))
    oracle=collect(win)
    return signature.astype(np.int32),rows,oracle


def one(job):
    import cv2
    from PIL import Image
    cv2.setNumThreads(1)
    profile,rec,ref,lut=job
    key=rec["key"]
    f=R9/profile/(key+".npz")
    ev=CACHE/"evidence/dense"/(key+".npz")
    check(digest(f)==rec["sha"],"R9 output mismatch")
    with np.load(f,allow_pickle=False) as z, np.load(ev,allow_pickle=False) as t:
        masks=np.unpackbits(z["projection_limited"],axis=2).astype(bool)
        independent=t["independent"]
        text=np.unpackbits(independent,axis=2)
    area,y,x,d,c,code=candidates(masks,text)
    layout=sha256(np.stack([y,x,code]).astype("<i4").tobytes()).hexdigest()
    path=Path(ref["GT_path"])
    check(digest(path)==ref["GT_sha256"],"GT file changed")
    raw=np.asarray(Image.open(path))
    check(raw.shape==(400,2048) and np.isin(raw,[*range(19),255]).all(),"GT format")
    gt=lut[raw]
    sig,rows,oracle=ledger(y,x,d,c,code,gt)
    valid=gt!=255
    p=np.where(masks.any(0),masks.argmax(0),C)
    hist=np.bincount(gt[valid].astype(np.int64)*(C+1)+p[valid],minlength=13*(C+1)).reshape(13,C+1)
    tp=np.diag(hist)[:C]
    h=np.stack([tp,hist.sum(0)[:C]-tp,hist.sum(1)[:C]-tp])
    return (area,h,sig,rows,oracle,[layout,sha256(independent.tobytes()).hexdigest(),ref["GT_sha256"]])


def run(scoring,dest,workers):
    ids=read(R9/"protocol.json")["ids"]
    old=read(R9/"frozen.json")
    index=read(scoring)
    refs={r["image_id"]:r for r in index["images"]}
    check(set(ids)==set(refs) and len(ids)==100,"Image cohort")
    lut=np.full(256,255,np.uint8)
    lut[:19]=index["map19_to13"]
    jobs=[]
    for p in NAMES:
        records=old["records"][p]
        check([r["key"] for r in records]==ids,"Image order")
        jobs.extend((p,r,refs[r["key"]],lut) for r in records)
    result=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j,record in enumerate(pool.map(one,jobs)):
            result.append(record)
            if j%20==0:
                print("Local",j+1,len(jobs),len(record[2]),flush=True)
    area,h,sig,rows,oracle,hashes=zip(*result)
    offsets=np.r_[0,np.cumsum(list(map(len,sig)))]
    dest.mkdir(parents=True,exist_ok=True)
    out=dest/"local_counts.npz"
    with out.open("xb") as f:
        np.savez_compressed(f,ids=ids,profiles=NAMES,offsets=offsets,area=area,h=h,
                            sig=np.concatenate(sig),rows=np.concatenate(rows),
                            oracle=np.concatenate(oracle),hashes=hashes)
    meta=dict(code=digest(Path(__file__)),source=digest(R9/"frozen.json"),
              index=digest(scoring),counts=digest(out),shape=[len(jobs),int(offsets[-1])],
              columns=["raw","valid","challenger_correct","donor_correct"],
              states=STATES,tiles=TILES)
    with (dest/"local_counts.json").open("x",encoding="utf8",newline="\n") as stream:
        json.dump(meta,stream,indent=2)
    print("Local complete",meta,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--scorer",type=Path,default=SCORER)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    run(args.scorer,args.out,args.workers)
