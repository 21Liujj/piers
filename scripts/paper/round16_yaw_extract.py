"""Exact integer intersections for each circular text shift. No labels, no GPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
from round12_joint_extract import CACHE, ROOT, STREAMS, read, digest, check

OUT = ROOT/"runs/round16/i1_yaw"


def orbit(s, t):
    # At shift k, compare s[y,x] with t[y,(x-k) mod W] for the entire panorama.
    w = s.shape[1]
    x = np.fft.rfft(s.astype(np.float64),axis=1)
    y = np.fft.rfft(t.astype(np.float64),axis=1)
    z = np.fft.irfft((x*y.conj()).sum(0),n=w)
    a = z.round().astype(np.int32)
    check(abs(a-z).max()<1e-5 and a.min()>=0 and a.max()<=min(s.sum(),t.sum()),"FFT rounding")
    check(a.sum()==s.sum(1,dtype=np.int64)@t.sum(1,dtype=np.int64),"Marginal identity")
    for k in (0,1,1024):
        check(a[k]==np.count_nonzero(s & np.roll(t,k,axis=1)),"Wrong shift")
    return a


def worker(pair):
    k,expected = pair
    src = STREAMS/(k+".npz")
    check(digest(src)==expected,"Semantic stream "+k)
    with np.load(src,allow_pickle=False) as z:
        p = z["index10"]
    check(p.shape==(13,400,2048) and p.dtype==np.float16,"Posterior")
    pred = p.argmax(0)
    with np.load(CACHE/"evidence/dense"/(k+".npz"),allow_pickle=False) as z:
        bits = z["independent"]
    t = np.unpackbits(bits,axis=2).astype(bool)
    s = pred[None,:,:]==np.arange(11)[:,None,None]
    check(s.shape==t.shape==(11,400,2048),"Shape")
    return np.stack([orbit(a,b) for a,b in zip(s,t)]), s.sum((1,2)), t.sum((1,2)), sha256(bits.tobytes()).hexdigest()


def run(n):
    src = STREAMS/"frozen.json"
    rec = {r["key"]:r["sha"] for r in read(src)["records"]}
    with np.load(ROOT/"runs/round13/spatial/features.npz",allow_pickle=False) as old:
        ids = old["ids"].tolist()
        check(set(ids)==set(rec) and len(ids)==len(rec)==100 and old["streams"].item()==digest(src),"IDs")
        with ProcessPoolExecutor(n) as pool:
            results=[]
            for i,x in enumerate(pool.map(worker,[(k,rec[k]) for k in ids])):
                results.append(x)
                if (i+1)%20==0:
                    print(i+1,"panoramas",flush=True)
        overlap,areas,ta,hashes = map(np.stack,zip(*results))
        check(np.array_equal(hashes,old["hashes"]) and np.array_equal(areas,old["area"][2]),"Evidence identity")
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"paired.npz").open("xb") as f:
        np.savez_compressed(f,ids=ids,overlap=overlap,area=areas,text_area=ta,
                            hashes=hashes,streams=digest(src),code=digest(Path(__file__)))
    print("PASS",overlap.shape,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=3)
    run(p.parse_args().workers)
