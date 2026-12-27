"""Rebuild outdoor accuracy contrasts, cost and historical comparisons from public archives."""
import argparse
from pathlib import Path
import numpy as np
from round16_visual import ROOT, ARMS, CHECKPOINT, manifest, read, digest, save, require, trace, spec
from round16_labels import jobs, verify
from round16_cost import protocol, ORDER
from round9_verify import weights, interval
from round15_score import compare

DATA=ROOT/"results"
OUT=DATA/"round16"
ROOMS=["dense","syn","replica"]
PAIRS=[("s12","d18"),("s18","d18"),("d12","d18"),("s12","s18"),("s12","d12"),
       ("s12","fp18"),("s12","index10"),("s12","index14")]


def evaluate(hist):
    n=len(hist)
    w=weights(n)
    truth=hist.sum(2)
    tp=hist.diagonal(axis1=1,axis2=2)
    denom=truth+hist.sum(1)-tp
    iou=(w@tp)*100/(w@denom).clip(1)
    q=iou.mean(1)
    return q,dict(miou=interval(q),iou=iou[0].tolist(),
                  accuracy=interval((w@tp.sum(1))*100/(w@truth.sum(1)).clip(1)))


def prior(part,folder,ids,arm):
    with np.load(DATA/f"round11/{folder}/{part}_paired.npz",allow_pickle=False) as z:
        items=z["ids"].tolist()
        require(len(set(items))==len(items)==len(ids) and set(items)==set(ids),"Mismatched cohort")
        j=z["arms"].tolist().index(arm)
        region=z["regions"].tolist().index("full")
        return z["hist"][[items.index(k) for k in ids],j,region].reshape(-1,13,13).astype(np.int64)


def results(z,part):
    sel=z["part"]==part
    ids=z["ids"][sel].tolist()
    h={a:z["hist"][sel,i].astype(np.int64) for i,a in enumerate(ARMS)}
    for a in ("line","fp18","index10","index14"):
        h[a]=prior(part,"lite" if a in ("line","fp18") else "cyclic",ids,a)
    truth=h["d18"].sum(2)
    require(all(np.array_equal(y.sum(2),truth) for y in h.values()),"Prior label support mismatch")
    score,report={},{}
    for a,x in h.items():
        score[a],report[a]=evaluate(x)
    changes={a+"-"+b:interval(score[a]-score[b]) for a,b in PAIRS}
    changes["interaction"]=interval((score["s12"]-score["d12"])-(score["s18"]-score["d18"]))
    return dict(images=len(ids),valid=int(truth.sum()),arms=report,delta_pp=changes,
                changed_vs_line=int(np.any(h["s18"]!=h["line"],axis=(1,2)).sum()))


def quality():
    path=OUT/"visual"
    rows=manifest(DATA/"round10")
    require(spec(rows)==read(path/"protocol.json") and all(r["checkpoint"]==CHECKPOINT for r in rows),
            "Inference sources or plan")
    _,meta=jobs(path,Path("."))
    with np.load(path/"paired.npz",allow_pickle=False) as z:
        data=dict(z)
    verify(data,meta)
    parts={k:results(data,k) for k in ROOMS}
    cfg=read(ROOT/"configs/piers/paper20261109/tasks.json")
    require(cfg["synpass13"]["classes"]==cfg["densepass13"]["classes"],"Class order")
    return dict(classes=cfg["densepass13"]["classes"],paired=digest(path/"paired.npz"),
                scorer=digest(Path(__file__).with_name("round16_labels.py")),parts=parts)


def timing():
    path=OUT/"cost"
    p=protocol(DATA)
    require(p==read(path/"protocol.json"),"Different cost protocol")
    refs={r["key"]:r["sha"] for r in read(OUT/"visual/frozen.json")["records"]}
    reads={a:[] for a in ARMS}
    last=0
    envs=set()
    for i,a in enumerate(ORDER):
        row=read(path/f"block{i}.json")
        envs.add((row["device"],row["torch"],row["cuda"]))
        require(row["protocol"]==digest(path/"protocol.json") and row["arm"]==a
                and row["stop_mj"]>row["start_mj"]>=last and row["elapsed_s"]>0
                and [r["key"] for r in row["rows"]]==p["queue"],"Wrong block")
        last=row["stop_mj"]
        for j,r in enumerate(row["rows"]):
            require(r["warm"]==(j<2) and r["ms"]>0 and r["sha"]==refs[r["key"]][ARMS.index(a)]
                    and r["reserved"]>=r["allocated"]>0 and r["tokens"]==sum(trace(a)),"Bad run")
        reads[a].append(row)
    require(len(envs)==1 and len(set(p["queue"]))==14,"Timing setup")
    stats,dist={},{}
    for a,blocks in reads.items():
        ms=np.array([[r["ms"] for r in block["rows"][2:]] for block in blocks])
        require(ms.shape==(2,12),"Unexpected timing shape")
        dist[a]=weights(12)@ms.mean(0)/12
        rec=[r for block in blocks for r in block["rows"][2:]]
        j=[(b["stop_mj"]-b["start_mj"])/12000 for b in blocks]
        stats[a]=dict(mean=interval(dist[a]),p50=float(np.median(ms)),p95=float(np.percentile(ms,95)),
                      blocks_ms=ms.mean(1).tolist(),peak=max(x["allocated"] for x in rec)/2**20,
                      reserved=max(x["reserved"] for x in rec)/2**20,tokens=sum(trace(a)),
                      blocks_j=j,joules=sum(j)/2,watts=sum(j)*12/sum(b["elapsed_s"] for b in blocks))
    contrasts={}
    for a,b in PAIRS[:5]:
        contrasts[a+"-"+b]=dict(speedup=interval(dist[b]/dist[a]),delta_ms=interval(dist[a]-dist[b]),
             allocated_saved_pct=100*(1-stats[a]["peak"]/stats[b]["peak"]),
             energy_saved_pct=100*(1-stats[a]["joules"]/stats[b]["joules"]))
    return dict(env=list(next(iter(envs))),arms=stats,contrasts=contrasts)


def run(mode):
    q=quality()
    for part,row in q["parts"].items():
        print(part,{a:round(x["miou"][0],3) for a,x in row["arms"].items()},row["delta_pp"]["s12-d18"])
    if mode=="preview":
        return
    t=timing()
    result=dict(quality=q,cost=t)
    target=OUT/"metrics.json"
    if mode=="score":
        save(target,result)
    else:
        require(compare(result,read(target)),"Changed R16 results")
    print("PASS",t["contrasts"]["s12-d18"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["preview","score","verify"])
    run(parser.parse_args().mode)
