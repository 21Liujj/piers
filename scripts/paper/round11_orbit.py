"""Frozen C2 sampling experiment. Only the second history changes direction.

Circular image extension is shared by both methods. A 90-degree input shift
is an out-of-group control, with no model selection on the shifted labels.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from PIL import Image
from round10_ring import (ROOT, FWD, PLANS, GRID, TOKENS, SemanticEngine,
                          Representatives, np, sha, save, merge, collect, rows_for)
from round9_i2_rope import PositionProbe

OUT=ROOT/"runs/round11/orbit"
ANGLES=(0,512,1024)
LAYOUTS={"ring":PLANS["ring"],"orbit":FWD+[(x+1024)%2048 for x in FWD]}
ARMS=("ring","orbit","ring_indexed","orbit_indexed")


def periodic(image):
    # Bicubic upsampling at x2, with periodic samples across the ERP meridian.
    h=4
    extended=np.pad(image,((0,0),(h,h),(0,0)),mode="wrap")
    up=Image.fromarray(extended).resize((4096+4*h,1024),Image.Resampling.BICUBIC)
    return np.asarray(up)[:,2*h:-2*h].copy()


class Trace(PositionProbe):
    def capture(self,module,args,outputs):
        Representatives.capture(self,module,args,outputs)

    def rotate(self,layer,original,xq,xk,freqs_cis,repeat_freqs_k=False):
        if self.indexed:
            return super().rotate(layer,original,xq,xk,freqs_cis,repeat_freqs_k)
        if self.active is None or not repeat_freqs_k or layer!=len(self.layers[-1]):
            raise ValueError("Invalid rotary dispatch")
        self.layers[-1].append(layer)
        return original(xq,xk,freqs_cis,repeat_freqs_k=True)


def worker(task):
    rows,out=task
    engine=SemanticEngine(ROOT,"i2",0,dict(mode="class_aware"))
    torch=engine.torch
    trace=Trace(engine)
    records=[]
    with torch.no_grad():
        for i,row in enumerate(rows):
            k=row["key"]
            path=Path(row["path"])
            if sha(path)!=row["rgb"] or engine.checkpoint_sha256!=row["checkpoint"]:
                raise ValueError("Unpaired input")
            with Image.open(path) as fp:
                rgb=np.array(fp.convert("RGB"))
            if rgb.shape!=(400,2048,3):
                raise ValueError("Noncanonical input")
            pred={}
            calls=0
            for shift in ANGLES:
                image=periodic(np.roll(rgb,shift,axis=1))
                if not shift:
                    base=image
                elif not np.array_equal(image,np.roll(base,2*shift,axis=1)):
                    raise ValueError("Image resampling doesn't commute with the shift")
                t=torch.from_numpy(image).permute(2,0,1).contiguous().float().div(255)
                x=((t-engine.mean)/engine.std).cuda()
                for arm in (ARMS if shift==0 else ARMS[:2]):
                    trace.indexed=arm.endswith("_indexed")
                    trace.begin_image(i==0 and trace.indexed)
                    starts=LAYOUTS[arm.split("_")[0]]
                    views=collect(engine,trace,x,starts)
                    if (trace.layers!=[[0,1,2,3]]*16 or trace.active is not None
                            or trace.failures or trace.pending or len(trace.reads)!=16
                            or trace.dense_checks!=16*int(trace.check_reference)):
                        raise ValueError("Unverified attention")
                    calls+=trace.calls
                    for taper in (True,False) if not shift else (True,):
                        tag=arm+("_"+str(shift) if taper else "_equal")
                        pred[tag]=np.roll(merge(torch,views,starts,taper),-shift,axis=1)
                    views.clear()
            dest=out/(k+".npz")
            with dest.open("xb") as f:
                np.savez_compressed(f,**pred)
            records.append(dict(key=k,sha=sha(dest),calls=calls,tokens=calls//18*sum(TOKENS),
                                input_commutes=True))
            if i%2==0:
                print("orbit",k,i+1,len(rows),flush=True)
    return records


def infer(n,out,profiles):
    rows=sum([rows_for(p) for p in profiles],[])
    if any(sorted(v)!=sorted(GRID) for v in LAYOUTS.values()):
        raise ValueError("Angular grids must coincide")
    out.mkdir(exist_ok=False,parents=True)
    save(out/"protocol.json",dict(rows=rows,code=sha(Path(__file__)),workers=n,seed=1234,
         bootstrap=10000,layouts=LAYOUTS,arms=ARMS,shifts=ANGLES,per_call_plan=TOKENS,
         primary="Orbit vs ring, changed pixel percentage after half roll and original full mIoU. "
                 "Compare separately for both historical datasets. No learned parameter.",
         secondary="Quarter roll, seam, indexed position factorial on original orientation. "
                   "Secondary equal weights. Half-roll equivariance applies only to the orbit plan.",
         resampling="Shared periodic bicubic, unroll each hard prediction to the original frame."))
    with ProcessPoolExecutor(max_workers=n) as pool:
        rec=sum(pool.map(worker,[(rows[j::n],out) for j in range(n)]),[])
    save(out/"frozen.json",dict(protocol=sha(out/"protocol.json"),records=rec))
    print("Frozen",len(rec),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=8)
    args=p.parse_args()
    infer(args.workers,OUT,["syn","dense"])
