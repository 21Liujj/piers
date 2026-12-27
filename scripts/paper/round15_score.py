"""Recompute the component, memory, energy and matched-quality comparisons on CPU."""
import argparse
from pathlib import Path
import numpy as np
import round15_ablate as ab
import round15_energy as energy
from round15_trace import SOURCE
from round15_ring import ARMS as RING,layout
from round13_indoor import ROOT,STAGE1,LORA,read,digest,require,save

DATA=ROOT/"results"
OUT=DATA/"round15"
REF=DATA/"round14/edge"
M=2**20
ORDER=["d18","s18","dense12","o12"]


def compare(new,old):
    if isinstance(new,dict):
        return isinstance(old,dict) and new.keys()==old.keys() and all(compare(v,old[k]) for k,v in new.items())
    if isinstance(new,list):
        return isinstance(old,list) and len(new)==len(old) and all(compare(a,b) for a,b in zip(new,old))
    if isinstance(new,float):
        return isinstance(old,(int,float)) and abs(new-old)<1e-9
    return new==old


def ci(v):
    return [float(v[0]),*np.quantile(v[1:],[.025,.975]).tolist()]


def bootstrap(n):
    return np.vstack([np.ones(n),np.random.default_rng(1234).multinomial(n,np.full(n,1/n),10000)])


def quality():
    d=OUT/"ring"
    p=read(d/"protocol.json")
    lock=read(d/"frozen.json")
    ref=DATA/"round13/factor"
    require(p["code"]==digest(Path(__file__).with_name("round15_ring.py")) and
            p["checkpoint"]==STAGE1 and p["lora"]==LORA and p["arms"]==RING and
            p["layout"]==layout("c4_index") and p["order"]==[0,2,1,3] and p["support"]==683 and
            p["reference"]==digest(ref/"frozen.json") and lock["protocol"]==digest(d/"protocol.json"),
            "Ring protocol mismatch")
    ids=[r["key"] for r in p["rows"]]
    require(len(set(ids))==len(ids)==373 and all([r[a]["key"] for r in lock["records"]]==ids
            for a in RING),"Unexpected cohort")
    different=sum(r["paired12"]["changed"] for r in lock["records"])
    with np.load(d/"paired.npz",allow_pickle=False) as new, \
         np.load(DATA/"round14/original/paired.npz",allow_pickle=False) as dense, \
         np.load(DATA/"round13/transfer/paired.npz",allow_pickle=False) as old:
        require(new["ids"].tolist()==ids and new["arms"].tolist()==RING
                and all(np.array_equal(new[k],z[k]) for k in ("ids","groups","gt_sha")
                        for z in (dense,old)),"Different IDs, groups or annotations")
        groups,inv=np.unique(new["groups"],return_inverse=True)
        require(len(groups)==68,"Room count")
        s=old["hist"][:,old["arms"].tolist().index("legacy18_raw")]
        o=old["hist"][:,old["arms"].tolist().index("c4_index_raw")]
        require(different==0 and np.array_equal(o,new["hist"][:,1]),"Bounded-support class drift")
        h=np.stack([dense["hist"],s,new["hist"][:,0],o],axis=1).astype(np.int64)
    require(h.shape==(373,4,8,8) and h.min()>=0 and np.all(h.sum(3)==h[:,:1].sum(3))
            and h[:,0].sum()==155096619,"Invalid paired confusion data")
    w=bootstrap(68)[:,inv]
    per={}
    stats={}
    for name,x in zip(ORDER,h.transpose(1,0,2,3)):
        tp=np.diagonal(x,axis1=1,axis2=2)
        iou=100*(w@tp)/(w@(x.sum(1)+x.sum(2)-tp)).clip(1)
        per[name]=iou.mean(1)
        stats[name]=dict(miou=ci(per[name]),classes=iou[0].tolist(),
            accuracy=ci(100*(w@tp.sum(1))/(w@x.sum((1,2))).clip(1)))
    contrasts={}
    for a,b in (("o12","d18"),("s18","d18"),("dense12","d18"),("o12","dense12"),("o12","s18")):
        contrasts[a+"-"+b]=ci(per[a]-per[b])
    contrasts["interaction"]=ci((per["o12"]-per["dense12"])-(per["s18"]-per["d18"]))
    return dict(images=373,groups=68,positions=373*512*1024,changed=different,
                arms=stats,delta_pp=contrasts,paired=digest(d/"paired.npz")),lock


def attribution():
    output={}
    for i,name in enumerate(("d18","s18","o12")):
        path=REF/f"block{i}.json"
        ref=read(path)
        t=read(OUT/"trace"/(name+".json"))
        require(t["code"]==digest(Path(__file__).with_name("round15_trace.py")) and
                t["merger"]==digest(SOURCE) and t["arm"]==name and t["reference"]==digest(path)
                and len(t["rows"])==3,"Profiler source mismatch")
        rows=[]
        for u,z in zip(t["rows"],ref["rows"][2:5]):
            r=u["records"]
            peak=max(v[5] for v in r)
            require(u["key"]==z["key"] and u["sha"]==z["sha"] and
                    u["peak"]==peak==z["peak_mib"]*M,"Trace does not reproduce reference")
            # CPython visits the first line of a multi-line call twice. Select
            # the event immediately before the model returns its prediction.
            calls=[j for j,v in enumerate(r[:-1]) if v[2].startswith(("out = model(","out=s.model("))
                   and r[j+1][2].startswith(("pred = out","pred=out"))]
            require(len(calls)==(12 if name=="o12" else 18),"Window count")
            forward=max(r[j+1][5] for j in calls)
            obs=dict(forward=forward/M,peak=peak/M)
            if name=="o12":
                j=next(j for j,v in enumerate(r) if v[2].startswith("merged=(maps"))
                obs["pair_sum_peak"]=r[j+1][5]/M
                require(peak==forward,"Unexpected circular peak")
            else:
                merge=[v for v in r if v[0]=="merge"]
                entry=merge[0][4]
                pos=next(j for j,v in enumerate(merge) if v[2].startswith("vals_r = vals.reshape"))
                require(merge[pos+1][4]==peak and peak-merge[pos][4]==72*M and
                        int(520*M)<=peak-entry<int(521*M),"Different legacy peak")
                obs.update(before=entry/M,workspace=(peak-entry)/M,
                           index_and_padding_bytes=peak-entry-520*M,last_copy_mib=72)
            rows.append(obs)
        require(rows[0]==rows[1]==rows[2],"Variation in memory profile")
        output[name]=rows[0]
    return output


def references(lock):
    expected={}
    for i,a in enumerate(("d18","s18","o12")):
        records=read(REF/f"block{i}.json")["rows"]
        expected[a]={r["key"]:r["sha"] for r in records}
    for a in RING:
        expected[a]={r[a]["key"]:r[a]["sha"] for r in lock["records"]}
    require(all(expected["paired12"][k]==v for k,v in expected["o12"].items()),"R14 ring drift")
    for a in ab.ARMS:
        if a not in expected:
            expected[a]=expected[a.split("_")[0]]
    return expected


def timing(refs):
    d=OUT/"ablation"
    proto=read(d/"protocol.json")
    require(ab.protocol()==proto,"Ablation protocol mismatch")
    rows=proto["reference"]["rows"]
    by={a:[] for a in ab.ARMS}
    for i,a in enumerate(ab.ORDER):
        b=read(d/f"block{i}.json")
        require(b["arm"]==a and b["protocol"]==digest(d/"protocol.json") and
                [r["key"] for r in b["rows"]]==[r["key"] for r in rows],"Timing block")
        for j,r in enumerate(b["rows"]):
            require(r["warm"]==(j<2) and r["sha"]==refs[a][r["key"]] and r["ms"]>0 and
                    sum(r["trace"])==ab.TOKENS[a],"Unexpected class map or timing budget "+a)
            if "merge_peak" in r:
                require(max(r["merge_peak"],r["forward_peak"])==r["allocated_peak"],"Later peak")
        by[a].append(b["rows"][2:])
    info={}
    dist={}
    for a,blocks in by.items():
        ms=np.array([[r["ms"] for r in block] for block in blocks])
        require(ms.shape==(2,12),"Timing dimensions")
        dist[a]=bootstrap(12)@ms.mean(0)/12
        x=sum(blocks,[])
        info[a]=dict(mean=ci(dist[a]),p50=float(np.median(ms)),p95=float(np.percentile(ms,95)),
                     blocks=ms.mean(1).tolist(),tokens=ab.TOKENS[a],
                     peak=max(r["allocated_peak"] for r in x)/M)
        if "before_merge" in x[0]:
            for k in ("forward_peak","before_merge","merge_peak"):
                info[a][k]=max(r[k] for r in x)/M
            info[a]["workspace"]=max(r["merge_peak"]-r["before_merge"] for r in x)/M
    diff={}
    for a,b in (("paired12","o12"),("paired12","d18_both"),("o12","d18_both"),
                ("s18_both","s18"),("o12","dense12")):
        diff[a+"-"+b]=dict(speedup=ci(dist[b]/dist[a]),ms=ci(dist[a]-dist[b]),
             peak_saved=info[b]["peak"]-info[a]["peak"])
    return dict(arms=info,contrasts=diff)


def power(refs):
    path=OUT/"energy"
    p=read(path/"protocol.json")
    require(p==energy.protocol(),"Energy protocol")
    records={a:[] for a in energy.ARMS}
    keys=[r["key"] for r in p["cohort"]["rows"][2:]]*p["cycles"]
    last=0
    for i,a in enumerate(energy.ORDER):
        v=read(path/f"block{i}.json")
        require(v["name"]==a and v["protocol"]==digest(path/"protocol.json") and
                v["stop_mj"]>v["start_mj"]>=last and v["elapsed_s"]>0 and
                v["sha"]==[refs[a][k] for k in keys],"Energy record "+a)
        last=v["stop_mj"]
        joules=(v["stop_mj"]-v["start_mj"])/1000
        records[a].append(dict(joules=joules,seconds=v["elapsed_s"],j_image=joules/len(keys)))
    stats={}
    for a,x in records.items():
        sec=sum(r["seconds"] for r in x)
        total=sum(r["joules"] for r in x)
        stats[a]=dict(blocks=x,j_image=total/(2*len(keys)),watts=total/sec,images=2*len(keys))
    return stats


def check_exports(ref):
    from round15_dense_check import check
    check(DATA,read(OUT/"dense_check/frozen.json"))
    smoke=read(OUT/"smoke.json")
    sample=read(OUT/"ablation/protocol.json")["reference"]["rows"][2]
    key=sample["key"]
    require(smoke["code"]==digest(Path(__file__).with_name("round15_predict.py"))
            and key==smoke["key"] and [x["arm"] for x in smoke["rows"]]==
            ["paired12","dense12","d18_both","s18_both"],"Smoke inputs")
    for row in smoke["rows"]:
        a=row["arm"]
        require(row["i1"] is False and row["head"]=="raw" and row["tokens"]==ab.TOKENS[a]
                and row["image_sha"]==sample["rgb"] and row["sha"]==ref[a][key],"Smoke "+a)


def run(mode):
    q,lock=quality()
    ref=references(lock)
    res=dict(quality=q,trace=attribution(),timing=timing(ref))
    if mode!="preview":
        res["energy"]=power(ref)
        if mode=="score":
            save(OUT/"metrics.json",res)
        else:
            check_exports(ref)
            require(compare(res,read(OUT/"metrics.json")),"Report changed")
    print("PASS",q["delta_pp"],flush=True)
    return res


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["preview","score","verify"])
    run(parser.parse_args().mode)
