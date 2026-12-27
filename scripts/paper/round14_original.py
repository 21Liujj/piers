"""Dense 18-view OmniSAM on all 373 SPAN8 validation images, semantic model only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np
from round13_indoor import ROOT,STAGE1,LORA,read,digest,save,require
from round13_transfer_score import label,split
from round13_transfer import manifest

OUT=ROOT/"runs/round14/original"


def inference(job):
    from indoor_matched_semantic import IndoorSemanticEngine
    rows,images,weights=job
    s=IndoorSemanticEngine(weights,"dense",0)
    require(s.lora_sha256==LORA,"Wrong LoRA")
    saved=[]
    for r in rows:
        k=r["key"]
        f=images/(k+".png")
        require(digest(f)==r["rgb"],"Different image")
        _,pred,info=s.predict(f)
        require(sum(s.trace)==73728 and info["forward_calls"]==18,"Wrong attention schedule")
        with (OUT/(k+".npy")).open("xb") as stream:
            np.save(stream,pred,allow_pickle=False)
        saved.append(dict(key=k,sha=sha256(pred.tobytes()).hexdigest()))
    return saved


def score(job):
    labels,rec,meta=job
    y,sha=label(labels,meta)
    k=rec["key"]
    pred=np.load(OUT/(k+".npy"),allow_pickle=False)
    require(sha256(pred.tobytes()).hexdigest()==rec["sha"] and pred.shape==(512,1024)
            and pred.dtype==np.uint8 and pred.max()<8,"Frozen map mismatch")
    keep=y<8
    h=np.bincount(8*y[keep].astype(np.int64)+pred.ravel()[keep],minlength=64).reshape(8,8)
    return h,sha


def run(opt):
    rows=[r for r in manifest() if r["part"]=="heldout"]
    require(digest(opt.weights)==STAGE1 and len(rows)==373,"Inputs")
    OUT.mkdir(exist_ok=False,parents=True)
    n=opt.workers
    with ProcessPoolExecutor(n) as pool:
        batches=pool.map(inference,[(rows[i::n],opt.images,opt.weights) for i in range(n)])
        index={r["key"]:r for batch in batches for r in batch}
    records=[index[r["key"]] for r in rows]
    save(OUT/"frozen.json",dict(records=records,workers=n,checkpoint=STAGE1,lora=LORA,
                              code=digest(Path(__file__)),tokens=73728,windows=18))
    print("Frozen",len(records),flush=True)
    meta={r["id"]:r for r in split("heldout")}
    with ProcessPoolExecutor(n) as pool:
        h,g=zip(*pool.map(score,[(opt.labels,r,meta[r["key"]]) for r in records]))
    with (OUT/"paired.npz").open("xb") as f:
        np.savez_compressed(f,ids=[r["key"] for r in rows],groups=[r["group"] for r in rows],
                           gt_sha=g,hist=np.stack(h))
    print("Scored",len(h),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--labels",type=Path,default=Path("/root/autodl-tmp/data_extra/SPAN8_PREP"))
    run(p.parse_args())
