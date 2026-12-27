"""Yaw stress test, fixed one image per Area 5 name group. Freeze all masks before scoring."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image
from round13_indoor import ROOT, STAGE1, LORA, digest, read, save, require
from round13_transfer_score import split, label, LABELS
from round15_ring import create, segment

OUT = ROOT/"runs/round15/yaw"
ARMS = ["d18","paired12"]
SHIFTS = [0,128,256]


def spec(base):
    prior = base/"round15/ring/protocol.json"
    rows = read(prior)["rows"]
    def rank(r):
        return sha256(("yaw15:"+r["key"]).encode()).hexdigest()
    selected = [min((r for r in rows if r["group"]==g),key=rank)
                for g in sorted({r["group"] for r in rows})]
    require(len(selected)==68, "Group count")
    return dict(code=digest(__file__), ring=digest(Path(__file__).with_name("round15_ring.py")),
                parent=digest(prior), selected=selected, shifts=SHIFTS, arms=ARMS, lora=LORA,
                checkpoint=STAGE1, primary="45 degree paired12 minus d18 overall mIoU on valid labels",
                secondary="90 degree mIoU and inverse-rolled class changes at all image positions")


def worker(job):
    arm, rows, weights, images = job
    if arm=="d18":
        from indoor_matched_semantic import IndoorSemanticEngine
        engine = IndoorSemanticEngine(weights,"dense",0)
        def predict(rgb):
            with BytesIO() as f:
                Image.fromarray(rgb).save(f,format="PNG",compress_level=0)
                f.seek(0)
                return engine.predict(f)[1]
    else:
        model = create(arm,weights)
        engine = model.engine
        def predict(rgb):
            return segment(model,arm,rgb)
    require(engine.lora_sha256==LORA and not engine.model.training, "Mode")
    records = []
    for i,r in enumerate(rows):
        key = r["key"]
        f = images/(key+".png")
        require(digest(f)==r["rgb"],"Input image")
        with Image.open(f) as im:
            rgb = np.asarray(im.convert("RGB"))
        pred = []
        for dx in SHIFTS:
            y = predict(np.roll(rgb,dx,axis=1))
            require(sum(engine.trace)==(73728 if arm=="d18" else 768) and not engine.audit["fallbacks"]
                    and y.dtype==np.uint8 and y.shape==(512,1024) and y.max()<8,"Prediction")
            pred.append(np.roll(y,-dx,axis=1))
        with (OUT/arm/(key+".npy")).open("xb") as stream:
            np.save(stream,np.stack(pred),allow_pickle=False)
        records.append(dict(key=key,sha=[sha256(y.tobytes()).hexdigest() for y in pred]))
        if i%6==0:
            print(arm,i+1,len(rows),flush=True)
    return records


def collect(job):
    rec, gt, root = job
    truth, h = label(root,gt)
    keep = truth<8
    hist, changed = [], []
    for arm in ARMS:
        key = rec[arm]["key"]
        pred = np.load(OUT/arm/(key+".npy"),allow_pickle=False)
        require([sha256(y.tobytes()).hexdigest() for y in pred]==rec[arm]["sha"],"Unfrozen masks")
        hist.append([np.bincount(8*truth[keep].astype(np.int64)+y.ravel()[keep],
                                  minlength=64).reshape(8,8) for y in pred])
        changed.append([int((y!=pred[0]).sum()) for y in pred])
    return hist,changed,h


def run(opt):
    require(digest(opt.weights)==STAGE1, "Weights")
    p = spec(ROOT/"runs")
    OUT.mkdir(parents=True,exist_ok=False)
    save(OUT/"protocol.json",p)
    rows = p["selected"]
    jobs = []
    for arm,n in zip(ARMS,(6,3)):
        (OUT/arm).mkdir()
        jobs.extend((arm,rows[j::n],opt.weights,opt.images) for j in range(n))
    by = {a:{} for a in ARMS}
    with ProcessPoolExecutor(len(jobs)) as pool:
        for job,result in zip(jobs,pool.map(worker,jobs)):
            by[job[0]].update({r["key"]:r for r in result})
    keys = [r["key"] for r in rows]
    records = [{a:by[a][k] for a in ARMS} for k in keys]
    save(OUT/"frozen.json",dict(protocol=digest(OUT/"protocol.json"),records=records))
    print("Frozen",len(keys),flush=True)
    meta = {r["id"]:r for r in split("heldout")}
    with ProcessPoolExecutor(6) as pool:
        h,c,g = zip(*pool.map(collect,[(r,meta[k],opt.labels) for r,k in zip(records,keys)]))
    with (OUT/"paired.npz").open("xb") as stream:
        np.savez_compressed(stream,ids=keys,groups=[r["group"] for r in rows],gt_sha=g,hist=np.stack(h),
                            changed=np.stack(c),arms=ARMS,shifts=SHIFTS)
    print("Done",np.sum(c,axis=0),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--labels",type=Path,default=LABELS)
    run(p.parse_args())
