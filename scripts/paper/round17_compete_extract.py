"""Label-free top-two competition counts on the frozen DensePASS index10 stream."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np
from round12_joint_extract import CACHE, ROOT, STREAMS, read, digest, check

OUT = ROOT/"runs/round17/i1_compete"


def summarize(prob, text):
    """[winner, runner, 2*text(winner) + text(runner)]. Unknown rivals get no bit."""
    check(prob.shape[0]==13 and text.shape==(11,*prob.shape[1:]), "Channels")
    check(np.isfinite(prob).all() and prob.min()>=0 and np.all((text==0)|(text==1)), "Inputs")
    p=prob.reshape(13,-1).astype(np.float32,copy=True)
    t=text.reshape(11,-1)
    cols=np.arange(p.shape[1])
    winner=p.argmax(0)
    p[winner,cols]=-1
    rival=p.argmax(0)
    keep=winner<11
    c,k,pos=winner[keep],rival[keep],cols[keep]
    support=2*t[c,pos].astype(np.int64)
    observed=k<11
    support[observed]+=t[k[observed],pos[observed]].astype(np.int64)
    e=np.bincount((c*13+k)*4+support,minlength=11*13*4).reshape(11,13,4)
    area=np.bincount(winner,minlength=13)[:11]
    check(np.array_equal(e.sum((1,2)),area) and not e[np.arange(11),np.arange(11)].any()
          and not e[:,11:,1::2].any(), "Invalid competition")
    return e.astype(np.int64),area.astype(np.int64),t.sum(1,dtype=np.int64)


def worker(row):
    k,expected=row
    path=STREAMS/(k+".npz")
    check(digest(path)==expected,"Changed predictions")
    with np.load(path,allow_pickle=False) as f:
        p=f["index10"]
    with np.load(CACHE/"evidence/dense"/(k+".npz"),allow_pickle=False) as f:
        bits=f["independent"]
    check(p.shape==(13,400,2048) and p.dtype==np.float16,"Unexpected stream")
    return (*summarize(p,np.unpackbits(bits,axis=2)),sha256(bits.tobytes()).hexdigest())


def run(n):
    prior=STREAMS/"frozen.json"
    refs={r["key"]:r["sha"] for r in read(prior)["records"]}
    with np.load(ROOT/"runs/round13/spatial/features.npz",allow_pickle=False) as f:
        ids=f["ids"].tolist()
        check(f["streams"].item()==digest(prior) and len(ids)==len(set(ids))==100 and
              set(ids)==set(refs),"Unmatched streams")
        with ProcessPoolExecutor(n) as pool:
            rows=list(pool.map(worker,[(k,refs[k]) for k in ids]))
        events,area,text_area,hashes=map(np.stack,zip(*rows))
        check(np.array_equal(f["area"][2],area) and np.array_equal(f["hashes"],hashes),"R13 mismatch")
    with np.load(ROOT/"runs/round16/i1_yaw/paired.npz",allow_pickle=False) as f:
        check(f["ids"].tolist()==ids and np.array_equal(f["text_area"],text_area)
              and np.array_equal(events[:,:,:,2:].sum((2,3)),f["overlap"][:,:,0]),"R16 mismatch")
    OUT.mkdir(exist_ok=False,parents=True)
    with (OUT/"paired.npz").open("xb") as f:
        np.savez_compressed(f,ids=ids,events=events,area=area,text_area=text_area,
            hashes=hashes,streams=digest(prior),code=digest(Path(__file__)))
    print("PASS",events.shape,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    run(parser.parse_args().workers)
