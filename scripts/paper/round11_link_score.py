"""GT scoring is separate from the counterfactual pass. Verification needs NumPy only."""
import argparse
import json
from pathlib import Path
from round11_link import ROOT, FIELDS, MAPS, TOKENS
from round9_verify import arrays, check, digest, interval, np, read, replay, weights

OUTCOMES = ["valid", "old_wrong", "corrected", "broken", "other_flip"]


def validate(out,ref,phase):
    p = read(out/"protocol.json")
    lock = read(out/"frozen.json")
    rows = read(ref/"protocol.json")["rows"]
    check(p["fields"]==FIELDS and p["maps"]==MAPS and p["tokens"]==TOKENS
          and p["seed"]==1234 and p["bootstrap"]==10000
          and p["code"]==digest(Path(__file__).with_name("round11_link.py"))
          and p["parent"]==digest(Path(__file__).with_name("round9_i2_rope.py"))
          and p["reference"]==digest(ref/"protocol.json")
          and p["ids"]==[r["key"] for r in rows] and len(set(p["ids"]))==180
          and lock["protocol"]==digest(out/"protocol.json")
          and lock["observations"]==digest(out/"observations.npz")
          and lock["query_count"]==737280 and lock["physical_forwards"]==3240,"Frozen protocol")
    z = arrays(out/"observations.npz")
    x = z["means"]
    check(x.shape==(180,16,4,len(FIELDS)) and z["maps"].shape==(180,len(MAPS),8,32)
          and z["flips"].shape==(180,8,32) and z["excess"].shape==(180,3)
          and z["flips"].min()>=0 and z["flips"].max()<=3200
          and z["excess"].max()<=2e-6 and np.isin(z["dense_checks"],[0,16]).all()
          and z["dense_checks"].sum()==16*p["workers"]
          and np.isfinite(x).all() and np.isfinite(z["maps"]).all(),"Counterfactual audit")
    span,tv,bound,dist,rad,scaled,alt,joint,changed = x.transpose(3,0,1,2)
    check(np.all(scaled<=joint+2e-6) and np.all(joint<=np.minimum(tv,alt)+2e-6)
          and np.all(tv<=bound+2e-6) and np.allclose(dist,rad*scaled,rtol=1e-6,atol=1e-7),
          "TV or value bound")
    r10 = read(phase/"protocol.json")
    check(r10["reference"]==p["reference"] and len(set(r10["ids"]))==24
          and read(phase/"metrics.json")["sha"]==digest(phase/"attention.npz"),"R10 phase sample")
    anchors = [p["ids"].index(k) for k in r10["ids"]]
    r10val = arrays(phase/"attention.npz")["x"].astype(float).mean(axis=(3,4))
    err = np.abs(x[anchors][:,:,:,[0,1,8]]-r10val).max(axis=(0,1,2))
    check(np.max(err)<=2e-5,"R10 query audit mismatch "+str(err))
    return rows,z,err


def tile_counts(y,old,new):
    check(y.shape in ((400,2048),(1024,2048)) and new.shape==old.shape==(400,2048),"Map size")
    ix = np.arange(len(y))*400//len(y)
    a,b = old[ix],new[ix]
    valid = y!=255
    wa,wb = (a!=y)&valid, (b!=y)&valid
    def tile(v):
        return v.reshape(8,len(y)//8,32,64).sum((1,3))
    return np.stack([tile(v) for v in (valid,wa,wa&~wb,wb&~wa,wa&wb&(a!=b))],axis=-1)


def score_counts(rows,z,out,ref):
    from round9_i2_rope_score import native_truth
    from round9_i2_rope import DENSE,SYN,rows_for
    source = {r["key"]:r["audit"] for r in read(ref/"frozen.json")["records"]}
    targets = {}
    for part in ("syn","dense"):
        group = [r for r in rows if r["profile"]==part]
        check(group==rows_for(part),"Group changed")
        targets[part] = native_truth(part,group)
    h = []
    for i,r in enumerate(rows):
        k,part = r["key"],r["profile"]
        old = (DENSE if part=="dense" else SYN)/(k+".npz")
        new = ref/(k+".npz")
        audit = new.with_suffix(".json")
        check(digest(old)==r["sparse"] and digest(audit)==source[k]
              and digest(new)==read(audit)["prediction"],"Changed prediction "+k)
        with np.load(old) as a, np.load(new) as b:
            oa,nb=a["base"],b["base"]
        check(np.array_equal((oa!=nb).reshape(8,50,32,64).sum((1,3)),z["flips"][i]),k)
        h.append(tile_counts(targets[part](k),oa,nb))
    with (out/"outcomes.npz").open("xb") as stream:
        np.savez_compressed(stream,ids=[r["key"] for r in rows],groups=[r["group"] for r in rows],
                            counts=np.stack(h),fields=OUTCOMES)


def ratio(a,b):
    check(np.all(b>0),"Undefined denominator")
    return 100*a/b


def rates(w,raw,h,mask):
    ncell = mask.sum((1,2))
    rawrate = ratio(w @ (raw*mask).sum((1,2)),w @ ncell*3200)
    valid,old,fix,brk,other = (w @ (h*mask[...,None]).sum((1,2))).T
    return dict(raw_flip=rawrate,valid_flip=ratio(fix+brk+other,valid),corrected=ratio(fix,valid),
                broken=ratio(brk,valid),other_flip=ratio(other,valid),net_accuracy=ratio(fix-brk,valid),
                among_wrong_corrected=ratio(fix,old),among_right_broken=ratio(brk,valid-old))


def compare_maps(w, raw, h, predictor):
    # Four largest of eight vertical cells at each longitude, within image.
    hi = np.argsort(np.argsort(-predictor,axis=1,kind="stable"),axis=1)<4
    check(np.all(hi.sum(1)==4),"Cell match")
    a,b = rates(w,raw,h,hi),rates(w,raw,h,~hi)
    return {"high":{k:float(x[0]) for k,x in a.items()},
            "low":{k:float(x[0]) for k,x in b.items()},
            "delta_pp":{k:interval(a[k]-b[k]) for k in a}}


def centered(x):
    return x-x.mean(1,keepdims=True)-x.mean(2,keepdims=True)+x.mean((1,2),keepdims=True)


def corr(x,y):
    return (x*y).sum((1,2))/np.sqrt((x*x).sum((1,2))*(y*y).sum((1,2))).clip(1e-12)


def bootstrap_corr(w,x,y):
    x = x-x.mean()
    y = y-y.mean()
    m = (w @ np.stack([x,y,x*y,x*x,y*y],axis=1)/len(x)).T
    var = (m[3]-m[0]**2)*(m[4]-m[1]**2)
    return interval((m[2]-m[0]*m[1])/np.sqrt(var.clip(1e-24)))


def analyze(out,ref,part,rows,z,saved):
    ix = np.array([r["profile"]==part for r in rows])
    ids,groups = saved["ids"][ix],saved["groups"][ix]
    h = saved["counts"][ix]
    raw,maps,means = z["flips"][ix],z["maps"][ix],z["means"][ix]
    n = len(h)
    check(n==(80 if part=="syn" else 100) and len(set(groups))==n
          and h.shape==(n,8,32,5) and h.min()>=0,"Sample size")
    file = ref/(part+"_paired.npz")
    check(digest(file)==read(ref/"metrics.json")[part]["paired"],"Historical counts")
    baseline = arrays(file)
    lookup = {k:i for i,k in enumerate(baseline["ids"])}
    order = [lookup[k] for k in ids]
    hist = baseline["hist"][order,1:3]
    right = np.trace(hist.reshape(n,2,13,13),axis1=2,axis2=3)
    valid,wrong,fix,brk,other = h.sum((1,2)).T
    check(np.array_equal(baseline["groups"][order],groups)
          and np.array_equal(baseline["changed_400x2048"][order],raw.sum((1,2)))
          and np.array_equal(hist[:,0].sum(1),valid)
          and np.array_equal(valid-wrong,right[:,0])
          and np.array_equal(fix-brk,right[:,1]-right[:,0])
          and np.all(h[...,2]+h[...,4]<=h[...,1])
          and np.all(h[...,3]+h[...,1]<=h[...,0]),"Native counts vs R9")
    w = weights(n)
    all_rates = rates(w,raw,h,np.ones_like(raw,dtype=bool))
    means_pooled = means.mean((0,1,2))
    grouped = {}
    corrected = maps[:,MAPS.index("output_scaled")]
    across = {}
    residuals = {}
    for j,name in enumerate(MAPS):
        x = maps[:,j]
        grouped[name] = compare_maps(w,raw,h,x)
        residuals[name] = (w @ corr(centered(x),centered(raw)))/n
        scores = means[:,:,:,FIELDS.index(name)].mean((1,2))
        across[name] = {k:bootstrap_corr(w,scores,v) for k,v in
                        dict(raw_flip=raw.mean((1,2)),corrected=fix/valid,broken=brk/valid,
                             net_accuracy=(fix-brk)/valid).items()}
    residuals["output_scaled-tv"] = residuals["output_scaled"]-residuals["tv"]
    # Fixed pre-label partition. The two groups have independent bootstrap draws.
    rank = np.lexsort((ids,-corrected.mean((1,2))))
    rng = np.random.default_rng(1234)
    sub = {}
    for name,ind in (("high",rank[:n//2]),("low",rank[n//2:])):
        m = len(ind)
        draws = np.vstack([np.ones(m),rng.multinomial(m,np.full(m,1/m),10000)])
        s = replay(hist[ind],["old","new"],draws)
        sub[name] = s["new"]-s["old"]
    sub["high-low"] = sub["high"]-sub["low"]
    full = replay(hist,["old","new"],w)
    return dict(n=n,reference=digest(file),query_count=n*4096,
        means=dict(zip(FIELDS,means_pooled.tolist())),excess=z["excess"][ix].max(0).tolist(),
        layer_output=means[:,:,:,FIELDS.index("output_scaled")].mean((0,1)).tolist(),
        history_output=means[:,:,:,FIELDS.index("output_scaled")].reshape(n,2,8,4).mean((0,1,3)).tolist(),
        all_counts=dict(zip(OUTCOMES,h.sum((0,1,2)).tolist())),
        aggregate_pct={k:interval(v) for k,v in all_rates.items()},
        full_miou_pp=interval(full["new"]-full["old"]),within_longitude=grouped,
        mean_spatial_correlation_after_row_column_removal={k:interval(v) for k,v in residuals.items()},
        across_image_correlations=across,image_group_miou_gain_pp={k:interval(v) for k,v in sub.items()})


def verify(a,b):
    if isinstance(a,dict):
        check(a.keys()==b.keys(),"Metric keys changed")
        for k in a:
            verify(a[k],b[k])
    elif isinstance(a,str):
        check(a==b,"Provenance")
    else:
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-8)


def main(root,score):
    out,ref,phase = root/"round11/link",root/"round9/i2_rope",root/"round10/phase"
    rows,z,err = validate(out,ref,phase)
    if score:
        score_counts(rows,z,out,ref)
    saved = arrays(out/"outcomes.npz")
    check(saved["ids"].tolist()==[r["key"] for r in rows]
          and saved["groups"].tolist()==[r["group"] for r in rows]
          and saved["fields"].tolist()==OUTCOMES,"Outcomes manifest")
    result = dict(code=digest(Path(__file__)),inference=digest(out/"frozen.json"),
                  outcomes=digest(out/"outcomes.npz"),r10_max_abs_diff=err.tolist(),
                  primary="Within longitude high minus low output_scaled raw flip rate (pp)",
                  uncertainty="Paired image/site resampling, 10,000 draws, pointwise percentile 95% intervals",
                  caution="Spatial correlations of attention with final class changes are diagnostic. "
                          "Query and pixel outcomes are dependent. No predictions were fitted.")
    for part in ("syn","dense"):
        r = result[part] = analyze(out,ref,part,rows,z,saved)
        print(part,"primary",r["within_longitude"]["output_scaled"]["delta_pp"]["raw_flip"],
              "net acc",r["aggregate_pct"]["net_accuracy"],"mIoU",r["full_miou_pp"],flush=True)
    dest = out/"metrics.json"
    if score:
        with dest.open("x") as f:
            json.dump(result,f,allow_nan=False,indent=2)
    else:
        verify(result,read(dest))
        print("PASS R11 attention diagnostics, native outcomes and paired intervals")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["score","verify"])
    parser.add_argument("--root",type=Path)
    options = parser.parse_args()
    score = options.stage=="score"
    main(options.root or ROOT/("runs" if score else "results"),score)
