"""Replicate fixed sampling geometry on the R9 fitting cohort, using no fitted model."""
import argparse
from pathlib import Path
import json
from round10_ring_score import (ROOT, ARMS, REGIONS, PAIRS, REF, histograms, sha, read,
                                check, compare, np)
from round9_verify import replay, weights, interval, arrays


def build(out,views,rows,records):
    from round9_fusion import truth, label
    labels=truth(rows,True)
    base={r["key"]:r for r in read(views/"complete.json")["records"]}
    h=[]
    for r in rows:
        key=r["image_id"]
        new,old=out/(key+".npz"),views/(key+".npz")
        check(sha(new)==records[key]["sha"] and sha(old)==base[key]["raw"],key)
        with np.load(new) as z, np.load(old) as orig:
            preds=[z[a] for a in ARMS]
            check(np.array_equal(preds[0],orig["base"]),"R9 line control changed at "+key)
        h.append(histograms(label(labels[key]),preds))
    with (out/"paired.npz").open("xb") as f:
        np.savez_compressed(f,ids=[r["image_id"] for r in rows],groups=[r["route"] for r in rows],
                            hist=h,arms=ARMS,regions=REGIONS)


def estimate(h):
    n=len(h)
    check(h.shape==(n,len(ARMS),5,169) and np.array_equal(h[:,:,0],h[:,:,1]+h[:,:,3])
          and np.all(h[:,:,2]<=h[:,:,1]) and np.all(h[:,:,4]<=h[:,:,3]),"Region totals")
    out={}
    for i,name in enumerate(REGIONS):
        v=replay(h[:,:,i],ARMS,weights(n))
        d={a+"-"+b:interval(v[a]-v[b]) for a,b in PAIRS if REF not in (a,b)}
        out[name]=dict(mIoU={k:float(x[0]) for k,x in v.items()},delta_pp=d)
    return out


def run(root,score):
    out=root/"round10/replica"
    ring=root/"round10/ring"
    views=root/"round9/views"
    proto=read(out/"protocol.json")
    frozen=read(out/"frozen.json")
    rows=[r for r in read(views/"protocol.json")["rows"] if r["part"]=="fit"]
    records={r["key"]:r for r in frozen["records"]}
    check(sha(out/"protocol.json")==frozen["protocol"] and proto["design"]==sha(ring/"protocol.json")
          and proto["code"]==sha(Path(__file__).with_name("round10_replica.py"))
          and len(rows)==len(records)==len(frozen["records"])==86
          and all((r["calls"],r["tokens"])==(54,27648) for r in records.values())
          and [(r["image_id"],r["route"],r["input_sha256"]) for r in rows]
          ==[(r["key"],r["group"],r["rgb"]) for r in proto["rows"]],"Frozen sample")
    if score:
        build(out,views,rows,records)
    path=out/"paired.npz"
    z=arrays(path)
    old=arrays(ring/"syn_paired.npz")
    check(z["ids"].tolist()==[r["image_id"] for r in rows] and set(z["ids"])==set(records)
          and z["groups"].tolist()==[r["route"] for r in rows]
          and z["arms"].tolist()==old["arms"].tolist()==ARMS
          and z["regions"].tolist()==old["regions"].tolist()==REGIONS
          and len(set(z["groups"])|set(old["groups"]))==166,"Shared groups or changed order")
    report=dict(code=sha(Path(__file__)),paired=sha(path),frozen=sha(out/"frozen.json"),
                replica=estimate(z["hist"]),combined_exploratory=estimate(
                    np.concatenate([old["hist"],z["hist"]])))
    file=out/"metrics.json"
    if score:
        with file.open("x") as f:
            json.dump(report,f,indent=2,allow_nan=False)
    else:
        check(compare(report,read(file)),"Paired intervals changed")
    for name in REGIONS:
        print(name,report["replica"][name]["delta_pp"]["ring_taper-line_taper"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["score","verify"])
    score=p.parse_args().stage=="score"
    run(ROOT/("runs" if score else "results"),score)
