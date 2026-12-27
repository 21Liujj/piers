"""R12 frozen semantic streams plus the R11 local pixel policy. NumPy-only replay.

python scripts/paper/round12_joint.py score
python scripts/paper/round12_joint.py verify
"""
import argparse
from round12_joint_extract import ROUTES, ROOT, read, check, digest, C, STRIDE, np, Path
from round11_i1 import same, ci, folds, write, DRAWS, SEED
from round9_i1 import metrics
from round10_risk import NAMES, BUDGETS

REF=ROOT/"results/round11"
OUT=ROOT/"results/round12/joint"
RISK=ROOT/"results/round10/risk"
POLICIES=("unchanged","semantic","direct","rotated","joint")
TABLES=dict(semantic="pixel_geometry",rotated="pixel_rotated",joint="pixel_joint")
CAPS=(30,20)


def load():
    meta=read(OUT/"counts.json")
    file=OUT/"counts.npz"
    check(meta["code"]==digest(Path(__file__).with_name("round12_joint_extract.py"))
          and meta["prior"]==digest(REF/"i1/local_counts.json")
          and meta["confidence"]==digest(Path(__file__).with_name("round11_i1_pixel_extract.py"))
          and meta["index"]==read(REF/"i1/local_counts.json")["index"]
          and meta["counts"]==digest(file),"Changed extraction")
    for name,h in meta["sources"].items():
        check(Path(name).name==name and digest(Path(__file__).with_name(name+".py"))==h,
              "Changed stream source")
    for key in ("protocol","frozen"):
        src=OUT.parent/"streams"/(key+".json")
        if src.exists():
            check(digest(src)==meta["protocol" if key=="protocol" else "streams"],"Stream manifest")
    with np.load(file,allow_pickle=False) as z:
        ids=z["ids"].tolist()
        native=z["native"]
        area=z["area"]
        off,delta,hist=z["offsets"],z["delta"],z["hist"]
        rgb=z["rgb"].tolist()
        check(len(set(ids))==len(ids)==100 and z["routes"].tolist()==list(ROUTES)
              and native.shape==(300,13,13) and area.shape==(300,C)
              and off[0]==0 and len(off)==301 and np.diff(off).min()>0
              and off[-1]==len(delta)==meta["rows"] and delta.min()>0
              and hist.shape==(len(delta),14) and hist.min()>=0 and hist.sum(1).min()>0
              and z["layout"].shape==(300,),"Count layout")
        check(digest(REF/"i1/local_counts.npz")==read(REF/"i1/local_counts.json")["counts"],
              "Prior hashes changed")
        with np.load(REF/"i1/local_counts.npz",allow_pickle=False) as prior:
            check(prior["ids"].tolist()==ids and np.array_equal(z["hashes"],prior["hashes"][:100,1:]),
                  "Image identity, GT or text drift")
    check(len(meta["records"])==100 and {v["key"] for v in meta["records"]}==set(ids)
          and all(v["calls"]==38 and v["tokens"]==14336 and v["changed_pixels"]==[0,0,0]
                  for v in meta["records"]),"Changed stream costs or cohort")
    for j,p in enumerate(ROUTES):
        path=REF/("lite" if p=="fp18" else "cyclic")
        ref=read(path/"metrics.json")
        check(digest(path/"frozen.json")==ref["frozen"]==meta["references"][path.name]
              and digest(path/"dense_paired.npz")==ref["dense"]["paired"],"R11 reference")
        rows={r["key"]:r["rgb"] for r in read(path/"protocol.json")["rows"] if r["part"]=="dense"}
        check([rows[k] for k in ids]==rgb,"Stream inputs changed")
        with np.load(path/"dense_paired.npz",allow_pickle=False) as z:
            order=[z["ids"].tolist().index(k) for k in ids]
            refh=z["hist"][order,z["arms"].tolist().index(p),0].reshape(100,13,13)
            check(np.array_equal(native[j*100:(j+1)*100],refh),"R11 hard confusion mismatch")
    check(np.all(native.sum(1)[:,:C]<=area) and
          np.all(native.sum(2).reshape(3,100,13)==native[:100].sum(2)),"Target drift")
    fold=folds(ids)
    prev=read(REF/"i1/protocol.json")
    check(prev["ids"]==ids and prev["folds"]==fold.tolist(),"R11 fold mismatch")
    path=RISK/"sparse_gates.npz"
    check(digest(path)==read(RISK/"frozen.json")["records"]["sparse"]["gates"],"Frozen thresholds")
    with np.load(path,allow_pickle=False) as z:
        check(z["ids"].tolist()==ids and np.array_equal(fold,z["fold"]),"R10 fold mismatch")
        cuts=z["calibration"][:,[BUDGETS.index(k) for k in CAPS],NAMES.index("projected"),0]
    models=REF/"i1/pixel_models.npz"
    check(digest(models)==read(REF/"i1/pixel.json")["models"],"Frozen decision tables")
    with np.load(models,allow_pickle=False) as z:
        tables={name:np.unpackbits(z["sparse_"+key],axis=2).astype(bool) for name,key in TABLES.items()}
    return ids,fold,cuts,tables,native,area,off,delta,hist


def summarize(h,g,raw,w):
    t=h.diagonal(axis1=1,axis2=2)
    y=h.sum(2)
    pred=h.sum(1)
    a,b,c=w@t,w@y,w@pred
    iou=100*a/(b+c-a).clip(1)
    native=dict(miou13=iou.mean(1),accuracy13=100*a.sum(1)/b.sum(1),
                correct13=a.sum(1),wrong13=(b-a).sum(1))
    t=t[:,:C]*g
    pred=pred[:,:C]*g
    y=y[:,:C]
    m=np.stack([t,pred-t,y-t],1)
    z,_=metrics(m,w,True)
    z.update(native)
    alarms=(y==0)&(pred>=16)
    details=dict(class_iou13=iou[0].tolist(),positive_queries=int((y>0).sum()),
                 valid_alarms=int(alarms.sum()),raw_alarms=int(((y==0)&(raw>=16)).sum()),
                 accepted=int(g.sum()),valid_mask_pixels=int(pred.sum()),raw_mask_pixels=int(raw.sum()))
    return z,details,alarms


def apply(j,source,w):
    ids,fold,cuts,tables,native,area,off,delta,hist=source
    start=100*j
    base=native[start:start+100].astype(np.int64)
    size=area[start:start+100].astype(np.int64)
    n=off[start:start+101]
    owner=np.repeat(np.arange(100),np.diff(n))
    code=np.concatenate([np.cumsum(delta[a:b])-1 for a,b in zip(n,n[1:])])
    cells=hist[n[0]:n[-1]]
    sig,pixel=np.divmod(code,STRIDE)
    pair=sig//800
    d,c=np.divmod(pair,C)
    geom=(sig//32)%25
    aligned,rotated=(sig//8)%4,(sig//2)%4
    u=geom*16+pixel//4
    uncertain=pixel%2==1
    check(d.max()<C and np.all(d!=c) and np.all(size[owner,c]>=16),"Candidate class")
    index=fold[owner]
    pred=dict(unchanged=np.zeros(len(code),bool),direct=aligned==2,
              semantic=tables["semantic"][index,pair,u],
              rotated=tables["rotated"][index,pair,u*4+rotated],
              joint=tables["joint"][index,pair,u*4+aligned])
    raw= cells.sum(1)
    valid=raw-cells[:,13]
    row=np.arange(len(code))
    correct,old=cells[row,c],cells[row,d]
    def count(cls,v):
        return np.bincount(owner*C+cls,weights=v,minlength=100*C).reshape(100,C).astype(np.int64)
    def total(v):
        return np.bincount(owner,weights=v,minlength=100).astype(np.int64)
    departures=count(d,raw)
    check(np.all((departures==0)|(size-departures>=16)),"Alarm support guard")
    for k in range(13):
        check(np.all(count(d,cells[:,k])<=base[:,k,:C]),"Candidate mass")
    output={}
    for b,cap in enumerate(CAPS):
        g=size>cuts[fold,b,None]
        eligible=g[owner,c]&g[owner,d]
        den=total(valid*eligible)
        low=total(valid*(eligible&uncertain))
        check(den.min()>0 and low.min()>0,"Empty per-image coverage")
        cases,draws,maps={}, {}, []
        alarm=None
        for name in POLICIES:
            action=pred[name]&eligible
            h=base.copy()
            for k in range(13):
                moved=cells[:,k]*action
                h[:,k,:C]+=count(c,moved)-count(d,moved)
            newsize=(size+count(c,raw*action)-count(d,raw*action))*g
            check(h.min()>=0 and np.array_equal(h.sum(2),base.sum(2)) and
                  np.array_equal(h[:,:,C:],base[:,:,C:]) and
                  np.array_equal(newsize>=16,(size*g)>=16) and
                  np.all(h.sum(1)[:,:C]*g<=newsize),"Exchange invariants")
            before=total(old*eligible)
            fix=total(correct*action)
            harm=total(old*action)
            gain=fix-harm
            check(np.array_equal(h.trace(axis1=1,axis2=2)-base.trace(axis1=1,axis2=2),gain),
                  "Native TP conservation")
            z,extra,reported=summarize(h,g,newsize,w)
            if alarm is None:
                alarm=reported
            z["boundary_accuracy"]=100*(w@(before+gain))/(w@den)
            uncertain_ok=total((old*eligible+(correct-old)*action)*uncertain)
            z["ambiguous_accuracy"]=100*(w@uncertain_ok)/(w@low)
            cases[name]=dict(**extra,**{k:float(v[0]) for k,v in z.items()},
                 valid_exchanged=int((valid*action).sum()),fixed=int(fix.sum()),damaged=int(harm.sum()),
                 new_alarms=int((reported&~alarm).sum()),removed_alarms=int((alarm&~reported).sum()))
            draws[name]=z
            maps.append(h)
        output[str(cap)]=(dict(arms=cases,boundary=int(den.sum()),ambiguous=int(low.sum()),
                              raw_candidates=int((raw*eligible).sum())),draws,np.stack(maps,1),g)
    return output


def contrast(a,b,within):
    names=["miou13","accuracy13","correct13","mask11","positive_iou","positive_recall",
           "negative_fpr","fp"]
    if within:
        names+=["boundary_accuracy","ambiguous_accuracy"]
    return {k:ci(a[k]-b[k]) for k in names}


def run(verify):
    source=load()
    w=np.vstack([np.ones(100),np.random.default_rng(SEED).multinomial(100,np.full(100,.01),DRAWS)])
    result=dict(code=digest(Path(__file__)),counts=digest(OUT/"counts.json"),
                design=digest(OUT/"design.json"),model=digest(REF/"i1/pixel_models.npz"),
                gate=digest(RISK/"sparse_gates.npz"),cuts=source[2].tolist(),
                routes=list(ROUTES),policies=list(POLICIES),seed=SEED,draws=DRAWS,
                settings={str(cap):dict(routes={},cross={}) for cap in CAPS})
    outputs={}
    by={}
    for j,p in enumerate(ROUTES):
        groups=apply(j,source,w)
        for cap,(record,z,h,g) in groups.items():
            outputs[p+"_"+cap]=h
            outputs[p+"_"+cap+"_gate"]=g
            record["delta"]={"joint-"+k:contrast(z["joint"],z[k],True)
                             for k in POLICIES if k!="joint"}
            result["settings"][cap]["routes"][p]=record
            by[cap,p]=z
            print(p,cap,"joint-semantic",record["delta"]["joint-semantic"]["miou13"],flush=True)
    for cap,s in result["settings"].items():
        for p in ROUTES[:2]:
            for k in ("unchanged","joint"):
                s["cross"]["index10-"+p+"_"+k]=contrast(by[cap,"index10"][k],by[cap,p][k],False)
        print(cap,"joint index10-fp18",s["cross"]["index10-fp18_joint"]["miou13"],flush=True)
    file=OUT/"paired.npz"
    if verify:
        with np.load(file,allow_pickle=False) as z:
            same(outputs,dict(z))
    else:
        with file.open("xb") as f:
            np.savez_compressed(f,**outputs)
    result["paired"]=digest(file)
    if verify:
        same(result,read(OUT/"metrics.json"))
        print("PASS R12 matched argmax counts, frozen gates, local policies and native comparisons")
    else:
        write(OUT/"metrics.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["score","verify"])
    run(parser.parse_args().stage=="verify")
