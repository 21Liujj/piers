"""Paired comparison of linear, interleaved and C2-equivariant field-of-view histories."""
import argparse
import json
from pathlib import Path
from round9_verify import (np, read, arrays, check, digest, replay, weights, interval, close)

ROOT=Path(__file__).resolve().parents[2]
PROFILES={"syn":80,"dense":100}
BASE=["line","line_indexed","r10_ring"]
PROPOSED=["ring","orbit","ring_indexed","orbit_indexed"]
EQUAL=[x+"_equal" for x in PROPOSED]
SHIFTED=[f"{x}_{d}" for d in (512,1024) for x in ("ring","orbit")]
ARMS=BASE+PROPOSED+EQUAL+SHIFTED
PAIRS=[("orbit","ring"),("ring","r10_ring"),("orbit","line"),("orbit","r10_ring"),
       ("orbit_indexed","ring_indexed"),("orbit_indexed","orbit"),("ring_indexed","ring"),
       ("ring_indexed","line_indexed"),("orbit_indexed","line_indexed"),
       ("ring_indexed","line"),("orbit_indexed","line"),
       ("ring_indexed_equal","line_indexed"),("orbit_indexed_equal","line_indexed"),
       ("ring_indexed_equal","ring_equal"),("orbit_indexed_equal","orbit_equal"),
       ("orbit_equal","ring_equal"),("ring_equal","line"),("ring_equal","ring"),
       ("orbit_equal","orbit")]+[(x+"_"+str(d),x) for d in (512,1024) for x in ("ring","orbit")]
STABILITY=["line_180","ring_180","orbit_180","ring_90","orbit_90"]


def verify_design(out,root):
    p=read(out/"protocol.json")
    lock=read(out/"frozen.json")
    prior=read(root/"round9/i2_rope/protocol.json")
    records={r["key"]:r for r in lock["records"]}
    check(p["rows"]==prior["rows"] and len(p["rows"])==len(records)==len(lock["records"])==180
          and p["seed"]==1234 and p["bootstrap"]==10000 and p["arms"]==PROPOSED
          and p["shifts"]==[0,512,1024] and digest(out/"protocol.json")==lock["protocol"]
          and p["code"]==digest(Path(__file__).with_name("round11_orbit.py"))
          and all(r["calls"]==144 and r["tokens"]==73728 and r["input_commutes"]
                  for r in records.values()),"Protocol")
    ring,orbit=[p["layouts"][k] for k in ("ring","orbit")]
    check(ring==read(root/"round10/ring/protocol.json")["geometry"]["ring"]["starts"]
          and sorted(orbit)==sorted(ring) and ring[:9]==orbit[:9] and len(set(orbit))==18
          and orbit[9:]==[(x+1024)%2048 for x in orbit[:9]],"Center or order changed")
    return p,records


def maps(root,profile,rows,records):
    from round9_i2_rope_score import native_truth
    from round9_i2_rope import DENSE, SYN, rows_for
    check(rows==rows_for(profile),"Prior rows changed")
    truth=native_truth(profile,rows)
    old={}
    for path in ("round10/ring","round10/yaw","round9/i2_rope"):
        old[path]={r["key"]:r for r in read(root/path/"frozen.json")["records"]}
    hist,changes=[],[]
    col=np.arange(2048)
    band=np.minimum(col,2047-col)<128
    for r in rows:
        k=r["key"]
        def path(name):
            file=root/name/(k+".npz")
            if name=="round9/i2_rope":
                meta=file.with_suffix(".json")
                check(digest(meta)==old[name][k]["audit"],k)
                expected=read(meta)["prediction"]
            else:
                expected=(records if name=="round11/orbit" else old[name])[k]["sha"]
            check(digest(file)==expected,k)
            return file
        orig=(SYN if profile=="syn" else DENSE)/(k+".npz")
        check(digest(orig)==r["sparse"],k)
        with np.load(orig) as b, np.load(path("round9/i2_rope")) as idx, \
                np.load(path("round10/ring")) as ring, np.load(path("round10/yaw")) as yaw:
            x={"line":b["base"],"line_indexed":idx["base"],"r10_ring":ring["ring_taper"]}
            line_shift=yaw["yaw"]
        z=arrays(path("round11/orbit"))
        x.update({v:z[v+"_0"] for v in PROPOSED})
        x.update({v:z[v] for v in EQUAL+SHIFTED})
        changes.append([np.count_nonzero(line_shift!=x["line"])]+[
            np.count_nonzero(x[a]!=x[a+"_"+str(d)]) for d in (1024,512) for a in ("ring","orbit")])
        gt=truth(k)
        valid=gt!=255
        offset=(gt.astype(np.int32)*13+band[None,:].astype(np.int32)*169)[valid]
        ix=np.arange(len(gt))*400//len(gt)
        h=[]
        for a in ARMS:
            m=x[a]
            check(m.dtype==np.uint8 and m.shape==(400,2048) and m.max()<13,k)
            flat=np.bincount(offset+m[ix][valid],minlength=338).reshape(2,169)
            h.append([flat.sum(0),flat[1]])
        hist.append(h)
    return dict(ids=[r["key"] for r in rows],routes=[r["group"] for r in rows],hist=np.stack(hist),
                changes=changes,arms=ARMS,stability=STABILITY)


def summarize(z,rows,root,part):
    ids=z["ids"].tolist()
    n=PROFILES[part]
    h=z["hist"]
    check(len(rows)==n==len(set(z["routes"]))==len(set(ids))
          and ids==[r["key"] for r in rows] and z["routes"].tolist()==[r["group"] for r in rows]
          and z["arms"].tolist()==ARMS and z["stability"].tolist()==STABILITY
          and h.shape==(n,len(ARMS),2,169) and np.all(h[:,:,0]>=h[:,:,1]),"Pairing")
    base=arrays(root/"round9/i2_rope"/(part+"_paired.npz"))
    old=arrays(root/"round10/ring"/(part+"_paired.npz"))
    b=base["hist"][[base["ids"].tolist().index(k) for k in ids]]
    o=old["hist"][[old["ids"].tolist().index(k) for k in ids]]
    check(np.array_equal(h[:,:2,0],b[:,1:]) and np.array_equal(h[:,2],o[:,5,:2]),"Prior mismatch")
    w=weights(n)
    result={}
    for j,name in enumerate(("full","seam128")):
        v=replay(h[:,:,j],ARMS,w)
        delta={a+"-"+b:interval(v[a]-v[b]) for a,b in PAIRS}
        delta["phase_by_orbit"]=interval((v["orbit_indexed"]-v["orbit"])-(v["ring_indexed"]-v["ring"]))
        result[name]=dict(mIoU={a:float(v[a][0]) for a in ARMS},delta_pp=delta)
    c=z["changes"]
    check(c.shape==(n,5) and c.min()>=0 and c.max()<=400*2048,"Invalid stability")
    vals=dict(zip(STABILITY,(w@c*(100/(n*400*2048))).T))
    result["stability"]=dict(
        pct={a:interval(v) for a,v in vals.items()},
        max_pixels={a:int(c[:,i].max()) for i,a in enumerate(STABILITY)},
        delta_pp={a+"-"+b:interval(vals[a]-vals[b]) for a,b in (
            ("orbit_180","ring_180"),("orbit_90","ring_90"),("ring_180","line_180"))})
    return result


def compare(a,b):
    if isinstance(a,dict):
        check(a.keys()==b.keys(),"Keys")
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,str):
        check(a==b,"Digest")
    else:
        close(a,b,"Statistics")


def run(score):
    root=ROOT/("runs" if score else "results")
    out=root/"round11/orbit"
    p,records=verify_design(out,root)
    report={"code":digest(Path(__file__)),"inference":digest(out/"frozen.json"),
            "unit":"Paired by image (DensePASS) or location (SynPASS). Percentage points.",
            "stability":"Hard predictions, inverse rolled. All 400x2048 pixels, no labels."}
    for part in PROFILES:
        rows=[r for r in p["rows"] if r["profile"]==part]
        f=out/(part+"_paired.npz")
        if score:
            with f.open("xb") as dest:
                np.savez_compressed(dest,**maps(root,part,rows,records))
        report[part]=summarize(arrays(f),rows,root,part)
        report[part]["sha"]=digest(f)
        print(part,report[part]["stability"]["pct"],flush=True)
        print(part,report[part]["full"]["mIoU"],flush=True)
    path=out/"metrics.json"
    if score:
        with path.open("x") as file:
            json.dump(report,file,indent=2,allow_nan=False)
    else:
        compare(report,read(path))
        print("PASS C2 protocol, comparison maps, matched counts, stability and intervals.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["score","verify"])
    run(parser.parse_args().stage=="score")
