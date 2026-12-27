"""Repeat the same label-blind competition extraction across three frozen semantic paths."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np
from round17_compete_extract import ROOT, STREAMS, CACHE, digest, read, check, summarize

OUT=ROOT/"runs/round17/i1_transfer"
ROUTES=["fp18","ring10","index10"]


def extract(row):
    k,expected=row
    path=STREAMS/(k+".npz")
    check(digest(path)==expected,"Semantic digest")
    with np.load(CACHE/"evidence/dense"/(k+".npz"),allow_pickle=False) as f:
        bits=f["independent"]
    t=np.unpackbits(bits,axis=2)
    with np.load(path,allow_pickle=False) as f:
        results=[summarize(f[name],t) for name in ROUTES]
    events,areas,texts=map(np.stack,zip(*results))
    check(np.all(texts==texts[:1]),"Text area invariant")
    return events,areas,texts[0],sha256(bits.tobytes()).hexdigest()


def run(n):
    prior=STREAMS/"frozen.json"
    refs={r["key"]:r["sha"] for r in read(prior)["records"]}
    with np.load(OUT.parent/"i1_compete/paired.npz",allow_pickle=False) as base, \
         np.load(ROOT/"runs/round13/spatial/features.npz",allow_pickle=False) as prev:
        ids=base["ids"].tolist()
        check(base["streams"].item()==digest(prior) and ids==prev["ids"].tolist() and len(ids)==100
              and set(ids)==set(refs),"Cohort mismatch")
        with ProcessPoolExecutor(n) as pool:
            rows=list(pool.map(extract,[(k,refs[k]) for k in ids]))
        events,area,text_area,hashes=map(np.stack,zip(*rows))
        area,events=area.swapaxes(0,1),events.swapaxes(0,1)
        check(np.array_equal(area,prev["area"]) and np.array_equal(events[2],base["events"])
              and np.array_equal(text_area,base["text_area"]) and np.array_equal(hashes,base["hashes"]),
              "Primary control")
    OUT.mkdir(exist_ok=False,parents=True)
    with (OUT/"paired.npz").open("xb") as f:
        np.savez_compressed(f,ids=ids,events=events,area=area,text_area=text_area,hashes=hashes,
                            streams=digest(prior),code=digest(Path(__file__)),routes=ROUTES)
    print("PASS",events.shape,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    run(parser.parse_args().workers)
