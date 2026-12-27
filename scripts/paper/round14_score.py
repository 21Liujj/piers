"""Verify the semantic-only speed/quality comparison from a clean checkout."""
from pathlib import Path
import argparse
import numpy as np
from round13_indoor import ROOT,read,save,require,digest
from round14_edge import protocol,ORDER,COUNTS
from round10_ring_score import compare

R=ROOT/"results"
D=R/"round14"
ARMS=ORDER[:3]


def ci(x):
    return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]


def report():
    p=protocol()
    require(p==read(D/"edge/protocol.json"),"Timing sources")
    f=read(D/"original/frozen.json")
    require(f["code"]==digest(Path(__file__).with_name("round14_original.py"))
            and f["checkpoint"]==p["checkpoint"] and f["lora"]==p["lora"],"Dense sources")
    with np.load(D/"original/paired.npz") as d,np.load(R/"round13/transfer/paired.npz") as old, \
            np.load(R/"indoor_matched20261112/paired_confusions.npz") as hist:
        for k in ("ids","gt_sha","groups"):
            require(np.array_equal(d[k],old[k]),"Split or GT mismatch")
        keys=d["ids"].tolist()
        require(keys==[r["key"] for r in f["records"]] and len(set(keys))==373,"Dense order")
        h=np.stack([d["hist"],*[old["hist"][:,old["arms"].tolist().index(a)] for a in
                    ("legacy18_raw","c4_index_raw")]],axis=1).astype(np.int64)
        g,inv=np.unique(d["groups"],return_inverse=True)
        idx=[hist["image_ids"].tolist().index(k) for k in keys]
        original=hist["original"][idx,:,:8].astype(np.int64)
    require(len(g)==68 and np.array_equal(original.sum(2),h[:,0].sum(2)) and
            np.all(h.sum(3)==h[:,:1].sum(3)) and h[:,0].sum()==155096619,"Class supports")
    def weights(n):
        return np.vstack([np.ones(n),np.random.default_rng(1234).multinomial(n,np.full(n,1/n),10000)])
    def scores(x,w):
        t=np.diagonal(x,axis1=1,axis2=2)
        return (100*(w@t)/(w@(x.sum(1)+x.sum(2)-t)).clip(1)).mean(1)
    w=weights(len(g))[:,inv]
    q={a:scores(h[:,i],w) for i,a in enumerate(ARMS)}
    diff=h[:,0]-original
    out=dict(images=len(keys),groups=len(g),old_miou=scores(original,w)[0],
        differing_images=int(np.any(diff,axis=(1,2)).sum()),net_correct=int(np.trace(diff.sum(0))),
        arms={},contrasts={},paired=digest(D/"original/paired.npz"))
    runs=[read(D/f"edge/block{i}.json") for i in range(6)]
    check=read(D/"edge/smoke.json")
    locked={r["key"]:r["sha"] for r in f["records"]}
    for a in ARMS:
        parts=[z for i,z in enumerate(runs) if ORDER[i]==a]
        for z in parts:
            require(z["arm"]==a and z["protocol"]==digest(D/"edge/protocol.json")
                    and [r["key"] for r in z["rows"]]==[r["key"] for r in p["rows"]],"Timing cohort")
            for i,r in enumerate(z["rows"]):
                require(r["warm"]==(i<2) and sum(r["trace"])==COUNTS[a] and r["ms"]>0
                        and r["sha"]==parts[0]["rows"][i]["sha"],"Replicate mismatch")
                if a=="d18":
                    require(r["sha"]==locked[r["key"]],"Dense output drift")
        require(not check[a]["backend_loaded"] and check[a]["head"]=="raw"
                and check[a]["sha"]==parts[0]["rows"][2]["sha"],"Standalone entry")
    require(check["d12"]["tokens"]==12288 and not check["d12"]["backend_loaded"],"Dense 12-window smoke")
    t={}
    for a in ARMS:
        rows=[z["rows"][2:] for z in runs if z["arm"]==a]
        ms=np.array([[r["ms"] for r in block] for block in rows])
        t[a]=weights(12)@ms.mean(0)/12
        out["arms"][a]=dict(miou=ci(q[a]),mean_ms=ci(t[a]),p50=float(np.median(ms)),
            p95=float(np.percentile(ms,95)),tokens=COUNTS[a],
            peak_mib=max(r["peak_mib"] for block in rows for r in block))
    for a,b in [("s18","d18"),("o12","s18"),("o12","d18")]:
        out["contrasts"][a+"-"+b]=dict(miou_pp=ci(q[a]-q[b]),speedup=ci(t[b]/t[a]),
            saved_mib=out["arms"][b]["peak_mib"]-out["arms"][a]["peak_mib"])
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["score","verify"])
    result=report()
    file=D/"edge/metrics.json"
    if parser.parse_args().stage=="score":
        save(file,result)
    else:
        require(compare(result,read(file)),"Summary mismatch")
    print("PASS",result["contrasts"])
