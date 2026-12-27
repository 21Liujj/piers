"""R13. Freeze the R11 checkpoints and schedules before evaluating the other 400 panoramas."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np
from PIL import Image
from round11_active import ROOT, read, digest, require
from round11_lite import Stream, save, count
from round11_cyclic import Cyclic

OUT=ROOT/"runs/round13/wild"
ARMS=["fp18","ring10","orbit10","index10","index14"]
RGB=ROOT.parent/"data_extra/WildPASS13/images"
Q8=ROOT/"runs/round11/lite_probe_bf/q8.pt"
WEIGHT_SHA="862176703aed6d0e033eb1e0d372a800c8ff4fc205c304e793a20af23c0f6c9e"


def sources():
    return {n:digest(Path(__file__).with_name(n+".py")) for n in (
        "round13_wild","round11_lite","round11_cyclic","round11_q8","round11_deploy",
        "round11_orbit","round9_i2_rope")}


def manifest():
    cfg=ROOT/"configs/piers/paper20261109/datasets"
    def samples(k):
        return read(cfg/(k+"_samples.json"))["samples"]
    dense={r["canonical_pixel_sha256"] for r in samples("densepass")}
    syn={r["canonical_pixel_sha256"] for r in samples("synpass")}
    wild=samples("wildpass")
    all_pixels={r["canonical_pixel_sha256"] for r in wild}
    require(len(dense)==100 and len(wild)==len(all_pixels)==500 and
            len(dense&all_pixels)==100 and not syn&all_pixels,"Unexpected transfer overlap")
    rows=[]
    for r in wild:
        if r["canonical_pixel_sha256"] in dense:
            continue
        name=Path(r["source"]["path"]).name
        require(name==Path(r["GT"]["path"]).name and name.endswith(".png"),"Bad RGB index")
        rows.append(dict(key=r["image_id"],id=int(Path(name).stem),rgb=r["source_sha256"],
                         pixels=r["canonical_pixel_sha256"],gt=r["GT_sha256"]))
    require(len(rows)==len({r["key"] for r in rows})==len({r["id"] for r in rows})==400,
            "Invalid external cohort")
    return rows


def worker(job):
    rows,full=job
    obj=Stream() if full else Cyclic(Q8,WEIGHT_SHA)
    records=[]
    for i,r in enumerate(rows):
        path=RGB/(str(r["id"])+".png")
        k=r["key"]
        require(r["rgb"]==digest(path),"Image changed "+k)
        with Image.open(path) as f:
            im=np.asarray(f.convert("RGB"))
            require(im.shape==(400,2048,3) and sha256(im.tobytes()).hexdigest()==r["pixels"],k)
        tmp=OUT/"tmp"/(k+".npy")
        if full:
            pred=obj.run(path,18)
            with tmp.open("xb") as f:
                np.save(f,pred)
            records.append(dict(key=k,sha=digest(tmp),checkpoint=obj.engine.checkpoint_sha256))
        else:
            data={"fp18":np.load(tmp,allow_pickle=False)}
            for arm in ARMS[1:]:
                data[arm]=obj.run(path,arm)
            file=OUT/(k+".npz")
            with file.open("xb") as dest:
                np.savez_compressed(dest,**data)
            records.append(dict(key=k,sha=digest(file),ref=digest(tmp),calls=62,
                                tokens=sum(count(int(a[-2:])) for a in ARMS)))
        if not i%10:
            print("FP" if full else "cyclic",k,i+1,len(rows),flush=True)
    return records


def run(n,resume):
    rows=manifest()
    require(1<=n<=40 and digest(Q8)==WEIGHT_SHA,"Worker count or Q8 digest")
    protocol=dict(rows=rows,arms=ARMS,sources=sources(),seed=1234,bootstrap=10000,
        workers=n,sha256=WEIGHT_SHA,primary="Four-class shared mIoU. index10 vs orbit10 and "
        "index10 vs fp18. Secondary matched direction and index14. Unchanged R11 models.",
        scope="Remove exact DensePASS pixel overlap before evaluation. Historical WildPASS data, "
              "external to the R11 model selection cohorts. Ignore uncovered labels. No text or fitting.")
    if resume:
        require(read(OUT/"protocol.json")==protocol and not (OUT/"frozen.json").exists(),
                "Cannot resume a changed or finished study")
    else:
        OUT.mkdir(exist_ok=False,parents=True)
        (OUT/"tmp").mkdir()
        save(OUT/"protocol.json",protocol)
    first=OUT/"baseline.json"
    if not first.exists():
        with ProcessPoolExecutor(max_workers=n) as pool:
            rec=sum(pool.map(worker,[(rows[i::n],True) for i in range(n)]),[])
        require(len(rec)==len(rows) and len({r["checkpoint"] for r in rec})==1,"FP stage")
        save(first,rec)
    prev={r["key"]:r["sha"] for r in read(first)}
    with ProcessPoolExecutor(max_workers=n) as pool:
        rec=sum(pool.map(worker,[(rows[i::n],False) for i in range(n)]),[])
    require(len(rec)==len(rows) and all(r["ref"]==prev[r["key"]] for r in rec),"Incomplete")
    save(OUT/"frozen.json",dict(protocol=digest(OUT/"protocol.json"),records=rec,baseline=digest(first)))
    print("Frozen",len(rec),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--resume",action="store_true",help="Continue after the completed FP18 stage")
    opt=p.parse_args()
    run(opt.workers,opt.resume)
