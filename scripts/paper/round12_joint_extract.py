"""R12 joint evaluation. Build sufficient statistics on frozen semantic streams.

python scripts/paper/round12_joint_extract.py --workers 4
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from round11_i1_local_extract import C, CACHE, ROOT, SCORER, candidates, read, digest, check, np
from round11_i1_pixel_extract import evidence, STRIDE
from round11_i1_pixel_infer import save

R11=ROOT/"runs/round11"
STREAMS=ROOT/"runs/round12/streams"
OUT=ROOT/"runs/round12/joint"
ROUTES=("fp18","ring10","index10")


def group(code,gt):
    """13 valid ground truth classes and one void slot per distinct input tuple."""
    keys,idx=np.unique(code,return_inverse=True)
    z=idx.reshape(-1)*14+np.where(gt==255,13,gt)
    hist=np.bincount(z,minlength=len(keys)*14).reshape(-1,14)
    return keys.astype(np.int32),hist.astype(np.int32)


def one(job):
    import cv2
    from PIL import Image
    cv2.setNumThreads(1)
    rec,old,meta,lut,hashes=job
    key=rec["key"]
    path=STREAMS/(key+".npz")
    check(digest(path)==rec["sha"],"Changed probability tensor")
    with np.load(CACHE/"evidence/dense"/(key+".npz"),allow_pickle=False) as ev:
        independent=ev["independent"]
    check(sha256(independent.tobytes()).hexdigest()==hashes[1],"Changed external masks")
    text=np.unpackbits(independent,axis=2)
    for src in old:
        check(digest(R11/src/path.name)==old[src],"Changed reference prediction")
    data=[]
    with np.load(path,allow_pickle=False) as z, np.load(R11/"lite"/path.name,allow_pickle=False) as lite, \
            np.load(R11/"cyclic"/path.name,allow_pickle=False) as cyclic:
        check(set(z.files)==set(ROUTES),"Wrong arms")
        for name in ROUTES:
            p=z[name]
            check(p.shape==(13,400,2048) and p.dtype==np.float16 and np.isfinite(p).all()
                  and p.min()>=0 and (p.sum(0,dtype=np.float32)>0).all(),"Invalid posterior")
            pred=p.argmax(0).astype(np.uint8)
            check(np.array_equal(pred,(lite if name=="fp18" else cyclic)[name]),"R11 argmax drift")
            masks=pred[None]==np.arange(C)[:,None,None]
            area,y,x,d,c,code=candidates(masks,text)
            pixel=evidence(p,y,x,d,c)
            combined=code*STRIDE+pixel
            layout=sha256(np.stack([y,x,combined]).astype("<i4").tobytes()).hexdigest()
            data.append((pred,area,y,x,combined,layout))
    # Candidate identities, semantic confidence bins, text flags and layout
    # checksums are finalized before annotations become available.
    f=Path(meta["GT_path"])
    check(digest(f)==hashes[2]==meta["GT_sha256"],"Changed annotations")
    raw=np.asarray(Image.open(f))
    check(raw.shape==(400,2048) and np.isin(raw,[*range(19),255]).all(),"Label shape")
    gt=lut[raw]
    valid=gt!=255
    check((gt[valid]<13).all(),"Invalid class remap")
    result=[]
    for pred,area,y,x,code,layout in data:
        native=np.bincount(gt[valid].astype(np.int64)*13+pred[valid],minlength=169).reshape(13,13)
        keys,h=group(code,gt[y,x])
        result.append((area,native,keys,h,layout))
    return result


def run(n,scoring):
    protocol=read(STREAMS/"protocol.json")
    frozen=read(STREAMS/"frozen.json")
    source=read(R11/"i1/local_counts.json")
    check(frozen["protocol"]==digest(STREAMS/"protocol.json")
          and protocol["arms"]==list(ROUTES) and protocol["shape"]==[13,400,2048]
          and protocol["dtype"]=="float16" and source["index"]==digest(scoring)
          and source["code"]==digest(Path(__file__).with_name("round11_i1_local_extract.py"))
          and source["counts"]==digest(R11/"i1/local_counts.npz"),"Stream or label freeze")
    for name,h in protocol["sources"].items():
        check(Path(name).name==name and digest(Path(__file__).with_name(name+".py"))==h,
              "Changed stream source")
    index=read(scoring)
    refs={r["image_id"]:r for r in index["images"]}
    lut=np.full(256,255,np.uint8)
    lut[:19]=index["map19_to13"]
    with np.load(R11/"i1/local_counts.npz",allow_pickle=False) as z:
        ids=z["ids"].tolist()
        hashes=z["hashes"][:100]
    old={}
    for src in ("lite","cyclic"):
        path=R11/src/"frozen.json"
        check(digest(path)==protocol["references"][src],"Changed R11 freeze")
        old[src]={r["key"]:r["sha"] for r in read(path)["records"]}
    rec={r["key"]:r for r in frozen["records"]}
    inputs={r["key"]:r for r in protocol["rows"]}
    check(set(rec)==set(ids)==set(inputs)==set(refs) and len(frozen["records"])==len(ids)==100
          and all(r["calls"]==38 and r["tokens"]==14336 and r["changed_pixels"]==[0,0,0]
                  for r in rec.values()),"Cohort or compute budget")
    jobs=[(rec[k],{src:v[k] for src,v in old.items()},refs[k],lut,hashes[i]) for i,k in enumerate(ids)]
    records=[]
    with ProcessPoolExecutor(max_workers=n) as pool:
        for j,r in enumerate(pool.map(one,jobs)):
            records.append(r)
            if j%10==0:
                print("R12 joint",j+1,len(jobs),flush=True)
    area,native,keys,hist,layout=zip(*(r[j] for j in range(3) for r in records))
    offsets=np.r_[0,np.cumsum(list(map(len,keys)))]
    delta=np.concatenate([np.diff(k,prepend=np.int32(-1)) for k in keys])
    OUT.mkdir(exist_ok=True,parents=True)
    dest=OUT/"counts.npz"
    with dest.open("xb") as stream:
        np.savez_compressed(stream,ids=ids,routes=ROUTES,offsets=offsets,delta=delta,hist=np.concatenate(hist),
                            area=area,native=native,layout=layout,hashes=hashes[:,1:],
                            rgb=[inputs[k]["rgb"] for k in ids])
    report=dict(code=digest(Path(__file__)),prior=digest(R11/"i1/local_counts.json"),
         confidence=digest(Path(__file__).with_name("round11_i1_pixel_extract.py")),
         streams=digest(STREAMS/"frozen.json"),protocol=digest(STREAMS/"protocol.json"),
         sources=protocol["sources"],references=protocol["references"],index=source["index"],
         rows=int(offsets[-1]),counts=digest(dest),records=frozen["records"])
    save(OUT/"counts.json",report)
    print("R12 done",report["rows"],"contexts",dest.stat().st_size,"bytes",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--scorer",type=Path,default=SCORER)
    args=parser.parse_args()
    run(args.workers,args.scorer)
