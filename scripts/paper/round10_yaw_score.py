"""Paired whole, fixed-world seam and origin-shift checks. NumPy-only verification."""
import argparse
from pathlib import Path
import json
from round9_verify import (replay, interval, weights, digest, check, close, arrays,
                           read, np, TOKENS)

ROOT = Path(__file__).resolve().parents[2]
ARMS = ["original","indexed","yaw","yaw_indexed"]


def make_counts(rows,part,out,frozen):
    from round9_i2_rope import DENSE, SYN, OUT, rows_for
    from round9_i2_rope_score import native_truth
    check(rows==rows_for(part),"Historical inputs changed")
    gt = native_truth(part,rows)
    orig = {r["key"]:r for r in read(OUT/"frozen.json")["records"]}
    hist, change = [], []
    cols = np.arange(2048)
    bands = (cols>=0, (cols<128)|(cols>=1920), (cols>=896)&(cols<1152))
    for row in rows:
        k = row["key"]
        f = (SYN if part=="syn" else DENSE)/(k+".npz")
        pos = OUT/(k+".npz")
        pair = out/(k+".npz")
        meta = pos.with_suffix(".json")
        check(digest(f)==row["sparse"] and digest(meta)==orig[k]["audit"]
              and digest(pos)==read(meta)["prediction"] and digest(pair)==frozen[k]["sha"],k)
        with np.load(f) as a, np.load(pos) as b, np.load(pair) as z:
            preds = np.stack([a["base"],b["base"],z["yaw"],z["yaw_indexed"]])
        check(preds.shape==(4,400,2048) and preds.max()<13 and preds.min()>=0,k)
        change.append(np.count_nonzero(preds[:2]!=preds[2:],axis=(1,2)))
        y = gt(k)
        u = np.arange(len(y))*400//len(y)
        raw = 13*y[None].astype(np.int32)+preds[:,u,:]
        hist.append([[np.bincount(p[(y!=255)&band],minlength=169) for band in bands]
                     for p in raw])
    with (out/(part+"_paired.npz")).open("xb") as dst:
        np.savez_compressed(dst,ids=[r["key"] for r in rows],groups=[r["group"] for r in rows],
                            arms=ARMS,hist=hist,change=change)


def analyze(z,ref,rows):
    n=len(rows)
    check(z["ids"].tolist()==[r["key"] for r in rows] and z["arms"].tolist()==ARMS
          and z["groups"].tolist()==[r["group"] for r in rows]
          and len(set(z["groups"]))==n and z["hist"].shape==(n,4,3,169),"Groups")
    idx={k:i for i,k in enumerate(ref["ids"])}
    check(np.array_equal(z["hist"][:,:2,0],ref["hist"][[idx[k] for k in z["ids"]],1:]),"R9")
    check(z["change"].shape==(n,2) and np.all((0<=z["change"])&(z["change"]<=400*2048)),"Count")
    w=weights(n)
    change=w@z["change"]*(100/(n*400*2048))
    result={"changed_pct":dict(original=interval(change[:,0]),indexed=interval(change[:,1]),
                               delta=interval(change[:,1]-change[:,0]))}
    for i,band in enumerate(("full","old_seam128","new_seam128")):
        score=replay(z["hist"][:,:,i], ARMS, w)
        a,b,c,d=(score[k] for k in ARMS)
        diffs={"yaw_indexed-yaw":d-c,"indexed-original":b-a,"yaw-original":c-a,
               "yaw_indexed-indexed":d-b,"phase_by_yaw":(d-c)-(b-a)}
        result[band]=dict(mIoU={k:float(v[0]) for k,v in score.items()},
                          delta_pp={k:interval(v) for k,v in diffs.items()})
    return result


def match(a,b):
    if isinstance(a,dict):
        check(a.keys()==b.keys(),"keys")
        for k in a:
            match(a[k],b[k])
    elif isinstance(a,str):
        check(a==b,"Digest mismatch")
    else:
        close(a,b,"Scores differ")


def run(out,prior,verify):
    protocol,lock=read(out/"protocol.json"),read(out/"frozen.json")
    frozen={r["key"]:r for r in lock["records"]}
    check(len(frozen)==len(lock["records"])==180 and protocol["arms"]==ARMS
          and protocol["roll"]==1024 and protocol["tokens"]==TOKENS
          and lock["protocol"]==digest(out/"protocol.json")
          and protocol["prior"]==digest(prior/"frozen.json")
          and protocol["code"]==digest(Path(__file__).with_name("round10_yaw.py"))
          and sum(r["checks"] for r in frozen.values())==16*protocol["workers"]
          and protocol["rows"]==read(prior/"protocol.json")["rows"]
          and set(frozen)=={r["key"] for r in protocol["rows"]},"Protocol")
    report={}
    for part in ("syn","dense"):
        rows=[r for r in protocol["rows"] if r["profile"]==part]
        if not verify:
            make_counts(rows,part,out,frozen)
        path=out/(part+"_paired.npz")
        report[part]=analyze(arrays(path),arrays(prior/path.name),rows)
        report[part]["sha"]=digest(path)
        print(part,report[part]["full"],flush=True)
    file=out/"metrics.json"
    if verify:
        match(report,read(file))
        print("PASS yaw paired counts and intervals")
    else:
        with file.open("x") as fp:
            json.dump(report,fp,allow_nan=False,indent=2)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["score","verify"])
    a=parser.parse_args()
    v=a.mode=="verify"
    root=ROOT/("results" if v else "runs")
    run(root/"round10/yaw",root/"round9/i2_rope",v)
