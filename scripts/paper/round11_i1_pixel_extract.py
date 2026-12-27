"""CPU scoring of frozen pixel probabilities against the immutable local contests.

python scripts/paper/round11_i1_pixel_extract.py --workers 4
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

from round11_i1_local_extract import C, CACHE, R9, OUT, SCORER, NAMES, candidates, read, digest, check, np
from round11_i1_pixel_infer import OUT as PIXEL, save, R3
from round11_i1_confidence import statistics

BANDS=8
STRIDE=BANDS*8


def evidence(p,y,x,d,c):
    v=p[c,y,x].astype(np.float32)
    u=p[d,y,x].astype(np.float32)
    total=p.sum(0,dtype=np.float32)[y,x]
    check(np.all(total>0) and np.all(v+u<=total+1.e-5),"Probability mass")
    ratio=np.divide(v,v+u,out=np.full_like(v,.5),where=(v+u)>0)
    band=np.minimum((ratio*BANDS).astype(np.int32),BANDS-1)
    large=2*(v+u)>=total
    uncertain=large&(3*v>=u)&(3*u>=v)
    return ((band*2+large)*2+(v>u))*2+uncertain


def group(code,features,gt,d,c):
    keys,ids=np.unique(code*STRIDE+features,return_inverse=True)
    ids=ids.reshape(-1)
    rows=np.column_stack([np.bincount(ids[mask],minlength=len(keys))
         for mask in (np.ones(len(ids),bool),gt!=255,gt==c,gt==d)]).astype(np.int32)
    return keys.astype(np.int32),rows


def one(job):
    import cv2
    from PIL import Image
    cv2.setNumThreads(1)
    p,rec,base_record,oldhash,oldsummary,meta,lut=job
    key=rec["key"]
    path=PIXEL/p/(key+".npy")
    check(rec==read(path.with_suffix(".json")) and digest(path)==rec["prediction"],
          "Posterior file changed")
    f=R9/p/(key+".npz")
    ev=CACHE/"evidence/dense"/(key+".npz")
    check(digest(f)==base_record["sha"],"Changed projection")
    with np.load(f,allow_pickle=False) as z,np.load(ev,allow_pickle=False) as t:
        masks=np.unpackbits(z["projection_limited"],axis=2).astype(bool)
        independent=t["independent"]
        text=np.unpackbits(independent,axis=2)
    _,y,x,d,c,code=candidates(masks,text)
    check(sha256(np.stack([y,x,code]).astype("<i4").tobytes()).hexdigest()==oldhash[0]
          and sha256(independent.tobytes()).hexdigest()==oldhash[1],"Changed challengers or text")
    probs=np.load(path,allow_pickle=False)
    check(probs.shape==(13,400,2048) and probs.dtype==np.float16,"Probability layout")
    pixel=evidence(probs,y,x,d,c)
    layout=sha256(pixel.astype(np.uint8).tobytes()).hexdigest()
    src=R3/p/(key+".npz")
    check(digest(src)==base_record["source"] and digest(src.with_suffix(".json"))==rec["source"],
          "Changed R3 replay")
    with np.load(src,allow_pickle=False) as z:
        summary,changed=statistics(probs,z["base"])
    check(changed==rec["changed"],"Replay counts")
    drift=float(np.max(abs(summary-oldsummary)))
    # No annotations are supplied until the new evidence has been computed.
    file=Path(meta["GT_path"])
    check(digest(file)==meta["GT_sha256"]==oldhash[2],"GT drift")
    gt=lut[np.asarray(Image.open(file))[y,x]]
    keys,rows=group(code,pixel,gt,d,c)
    return keys,rows,layout,drift


def run(n,scoring):
    frozen=read(PIXEL/"frozen.json")
    protocol=read(PIXEL/"protocol.json")
    ids=read(R9/"protocol.json")["ids"]
    prior=read(R9/"frozen.json")["records"]
    source=read(OUT/"local_counts.json")
    check(frozen["protocol"]==digest(PIXEL/"protocol.json")
          and protocol["code"]==digest(Path(__file__).with_name("round11_i1_pixel_infer.py"))
          and protocol["source"]==source["source"]==digest(R9/"frozen.json")
          and source["code"]==digest(Path(__file__).with_name("round11_i1_local_extract.py"))
          and source["index"]==digest(scoring)
          and protocol["ids"]==ids and protocol["profiles"]==list(NAMES),
          "Frozen replay or contest protocol")
    check(source["counts"]==digest(OUT/"local_counts.npz")
          and read(OUT/"confidence.json")["confidence"]==digest(OUT/"confidence.npz"),
          "Expected the R11 prior scopes")
    with np.load(OUT/"local_counts.npz",allow_pickle=False) as z, \
            np.load(OUT/"confidence.npz",allow_pickle=False) as cf:
        check(z["ids"].tolist()==cf["ids"].tolist()==ids,"Image order")
        hashes=z["hashes"]
        oldcodes,oldrows,oldoff=z["sig"],z["rows"],z["offsets"]
        oldsummary=cf["x"]
    index=read(scoring)
    refs={v["image_id"]:v for v in index["images"]}
    lut=np.full(256,255,np.uint8)
    lut[:19]=index["map19_to13"]
    jobs=[]
    for j,p in enumerate(NAMES):
        rec=frozen["records"][p]
        check([v["key"] for v in rec]==ids==[v["key"] for v in prior[p]],"Prediction order")
        for i,key in enumerate(ids):
            jobs.append((p,rec[i],prior[p][i],hashes[100*j+i],oldsummary[i,j],refs[key],lut))
    result=[]
    with ProcessPoolExecutor(max_workers=n) as pool:
        for j,r in enumerate(pool.map(one,jobs)):
            code,rows=r[:2]
            span=slice(oldoff[j],oldoff[j+1])
            sig,start=np.unique(code//STRIDE,return_index=True)
            check(np.array_equal(sig,oldcodes[span]) and
                  np.array_equal(np.add.reduceat(rows,start,axis=0),oldrows[span]),
                  "New evidence must sum exactly to every prior contest")
            result.append(r)
            if j%20==0:
                print("Pixel",j+1,len(jobs),len(code),"max drift",r[-1],flush=True)
    keys,rows,layout,drift=zip(*result)
    offsets=np.r_[0,np.cumsum(list(map(len,keys)))]
    path=OUT/"pixel_counts.npz"
    # Positive adjacent key differences are compression friendly.
    delta=np.concatenate([np.diff(k,prepend=np.int32(-1)) for k in keys])
    with path.open("xb") as stream:
        np.savez_compressed(stream,ids=ids,profiles=NAMES,delta=delta,rows=np.concatenate(rows),
                            offsets=offsets,layout=layout,drift=drift)
    report=dict(code=digest(Path(__file__)),local=digest(OUT/"local_counts.json"),
                summary=digest(OUT/"confidence.json"),counts=digest(path),
                infer_protocol=protocol,infer_frozen=frozen,bands=BANDS,
                labels=source["index"],max_drift=max(drift),rows=int(offsets[-1]))
    save(OUT/"pixel_counts.json",report)
    print("Pixel complete",len(jobs),int(offsets[-1]),"bytes",path.stat().st_size,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--scorer",type=Path,default=SCORER)
    options=parser.parse_args()
    run(options.workers,options.scorer)
