"""Content-adaptive angular registration of a fixed 18-window budget."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
from PIL import Image
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"runs/round11/canon"
W=2048
SHIFTS=(137,512,1024)


def signature(rgb):
    """A cyclic, nonnegative, integer edge measure at the original resolution."""
    x=rgb.astype(np.int16)
    return (np.abs(x-np.roll(x,1,axis=1)).sum((0,2),dtype=np.int64)
            +np.abs(np.diff(x,axis=0)).sum((0,2),dtype=np.int64))


def loss(grid):
    centers=(np.array(grid,dtype=np.int64)+256)%W
    dist=np.abs((np.arange(W)[:,None]-centers+W//2)%W-W//2).min(1)
    if dist.max()!=57 or not np.array_equal(dist[:1024],dist[1024:]):
        raise ValueError("Invalid covering geometry")
    return dist*dist


def choose(s,cost):
    # All shifts of the fixed 18-center design. The squared error has period W/2.
    energy=np.correlate(np.r_[s,s[:-1]],cost,"valid")
    if energy.min()<0 or not np.array_equal(energy[:1024],energy[1024:]):
        raise ValueError("Angular score failed its symmetry check")
    result=[]
    for values in (energy,-s):
        candidates=np.flatnonzero(values==values.min())
        if len(candidates)>1:
            # Lexicographic tie-breaking on cyclic signatures is equivariant
            # provided the image signature has a trivial stabilizer.
            keys=[np.roll(s,-int(i)).astype(">i8").tobytes() for i in candidates]
            if len(set(keys))!=len(keys):
                raise ValueError("Nontrivial signature symmetry: no unique origin")
            origin=int(candidates[keys.index(max(keys))])
        else:
            origin=int(candidates[0])
        result.append(origin)
    z=max(1,int(s.sum()))
    return result,[float(energy[j]/z) for j in (0,*result)]


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def cohort(root):
    rows=read(root/"round10/ring/protocol.json")["rows"]
    rows+=[dict(r,profile="replica") for r in read(root/"round10/replica/protocol.json")["rows"]]
    if len(set(r["key"] for r in rows))!=266:
        raise ValueError("Unexpected cohort")
    return rows


def sample(rows):
    return [r["key"] for part in ("syn","replica","dense")
            for r in sorted((r for r in rows if r["profile"]==part),
                            key=lambda r:sha256(("R11/yaw137/"+r["key"]).encode()).hexdigest())[:12]]


def worker(task):
    from round11_orbit import periodic
    from round10_ring import PLANS, Representatives, SemanticEngine, merge, collect
    rows,subset=task
    plan=PLANS["ring"]
    cost=loss(plan)
    engine=SemanticEngine(ROOT,"i2",0,dict(mode="class_aware"))
    tracker=Representatives(engine)
    torch=engine.torch
    def infer(rgb):
        scaled=periodic(rgb)
        t=torch.from_numpy(scaled).permute(2,0,1).contiguous().float().div(255)
        tensor=((t-engine.mean)/engine.std).cuda()
        views=collect(engine,tracker,tensor,plan)
        pred=merge(torch,views,plan,True)
        tracker.views.clear()
        return pred
    rows_out=[]
    with torch.no_grad():
        for i,r in enumerate(rows):
            key=r["key"]
            path=Path(r["path"])
            if r["rgb"]!=digest(path) or engine.checkpoint_sha256!=r["checkpoint"]:
                raise ValueError("Input or weights changed")
            with Image.open(path) as im:
                rgb=np.array(im.convert("RGB"))
            if rgb.shape!=(400,W,3):
                raise ValueError("Unexpected shape")
            sig=signature(rgb)
            origins,obj=choose(sig,cost)
            data={}
            for name,j in zip(("weighted","peak"),origins):
                data[name]=np.roll(infer(np.roll(rgb,-j,axis=1)),j,axis=1)
            # Independent physically transformed inputs, not shifted predictions.
            for shift in SHIFTS:
                rolled=np.roll(rgb,shift,axis=1)
                rotated,_=choose(signature(rolled),cost)
                for t,j in enumerate(origins):
                    if (rotated[t]-j)%W!=shift or not np.array_equal(
                            np.roll(rgb,-j,axis=1),np.roll(rolled,-rotated[t],axis=1)):
                        raise ValueError("Canonical image not identical")
                if shift==137 and key in subset:
                    for name,j in zip(("weighted","peak"),rotated):
                        data[name+"_137"]=np.roll(infer(np.roll(rolled,-j,axis=1)),j-shift,axis=1)
                    data["base_137"]=np.roll(infer(rolled),-shift,axis=1)
            if r["profile"]=="replica":
                data["base"]=infer(rgb)
            file=OUT/(key+".npz")
            with file.open("xb") as f:
                np.savez_compressed(f,**data,signature=sig)
            rows_out.append(dict(key=key,sha=digest(file),origins=origins,moment=obj,
                                confirmed=list(SHIFTS),calls=18*len(data)))
            if i%4==0:
                print("registered",key,i+1,len(rows),flush=True)
    return rows_out


if __name__=="__main__":
    from round10_ring import PLANS,save
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=8)
    n=p.parse_args().workers
    rows=cohort(ROOT/"runs")
    keys=sample(rows)
    OUT.mkdir(exist_ok=False,parents=True)
    save(OUT/"protocol.json",dict(code=digest(Path(__file__)),rows=rows,physical_shift_subset=keys,
        shifts=SHIFTS,plan=PLANS["ring"],workers=n,seed=1234,bootstrap=10000,
        primary="Weighted origin vs strongest-column origin, 13-class full mIoU on each cohort. "
                "Re-inference after 137px vs unregistered ring on deterministic subset.",
        scope="Frozen periodic resampling. No labels, no fitted head, same 18 passes. "
              "Canonicalization does not promise robustness to pitch, interpolation or appearance."))
    with ProcessPoolExecutor(max_workers=n) as pool:
        records=sum(pool.map(worker,[(rows[i::n],keys) for i in range(n)]),[])
    save(OUT/"frozen.json",dict(records=records,protocol=digest(OUT/"protocol.json")))
    print("Frozen",len(records))
