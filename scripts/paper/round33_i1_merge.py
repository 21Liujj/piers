"""Fold standardized R26 heads into two affine maps on a shared input dictionary."""
import argparse
from round26_i1_scores import (OUT as R26, ROOT, CONS, Path, np, read, digest, write, same,
    check, CLASSES, C, SEED, DRAWS, SPLITS, decode, inputs, schedule, decide, replay, predict)
from round13_i1_spatial_extract import SEM, TEXT
from round10_presence import sigmoid

OUT = ROOT/"results/round33/i1_merge"
ARMS = ["semantic31", "centered32", "mean", "merged", "taylor"]
COLS = ["log_size", "log_stable", "log_out", "log_in", "out_fraction",
        "mean_near", "mean_wide", "mean_pix_div8", "mean_pix_bit2", "mean_pix_bit0",
        "mean_sig_bit0"] + ["query_"+c for c in CLASSES[:C]] + SEM + [TEXT[7],
        "adaptive", "removal", "scale_mean", "rival", "s100", "s200", "control", "full", "only"]


def dictionary(designs):
    """Preserve every original column, including separately computed scale features."""
    base = list(range(32))
    mapping = {
        "24_semantic31":base[:31], "24_centered32":base, "24_adaptive":base+[32],
        "24_removal":base+[33], "24_mean":base+[34], "24_compete":base+[35],
        "24_joint":base+[35,32], "22_s100":base+[36], "22_s200":base+[37],
        "22_joint":base+[35,34], "21_control":base+[38], "21_joint":base+[35,38],
        "18_semantic_removal":base[:31]+[33], "18_full":base+[39], "18_only":base+[40]}
    extra = ["24_adaptive", "24_removal", "24_mean", "24_compete", "22_s100",
             "22_s200", "21_control", "18_full", "18_only"]
    x = np.concatenate([designs["24_centered32"]]+[designs[n][:,:,-1:] for n in extra],2)
    check(list(mapping)==list(designs) and x.shape==(100,C,len(COLS))
          and len(set(COLS))==41 and np.isfinite(x).all(), "Feature dictionary")
    for name,cols in mapping.items():
        check(len(set(cols))==len(cols) and np.array_equal(x[:,:,cols],designs[name]), name)
    return x,mapping


def affine(x,coef):
    return x @ coef[:,1:].T + coef[:,0]


def score_merge(x,coef):
    a,r = np.moveaxis(affine(x,coef),-1,0)
    return a-np.logaddexp(0.,-r)


def fit_merge(data,tr,x,mapping):
    """Use no calibration or test labels. Reconstruct the standardized members independently."""
    raw = np.zeros((len(mapping),2,x.shape[2]+1))
    members,logits = [],[]
    counts = data["counts"][tr]
    for j,(name,cols) in enumerate(mapping.items()):
        z = data["x"][name]
        a,s,p,params = predict(z,tr,counts)
        d = len(cols)
        mu,scale = params[:2*d].reshape(2,d)
        beta = params[2*d:].reshape(2,d+1)
        b = beta[:,1:]/scale
        raw[j][:,1+np.asarray(cols)] = b
        raw[j,:,0] = beta[:,0]-b@mu
        r = ((z-mu)/scale)@beta[1,1:]+beta[1,0]
        check(np.max(abs(sigmoid(r)-p)) < 1.e-10, "Recall reconstruction")
        logits.append(np.stack([a,r],axis=-1))
        members.append(s)
    logits = np.stack(logits)
    members = np.stack(members)
    coef = raw.mean(0)
    pooled = affine(x,coef)
    err = np.array([np.max(abs(np.stack([affine(x,b) for b in raw])-logits)),
                    np.max(abs(pooled-logits.mean(0)))])
    check(err.max()<1.e-10, "Affine alignment")
    mean = members.mean(0)
    merged = score_merge(x,coef)
    r = logits[:,:,:,1]
    center = r.mean(0)
    variance = ((r-center)**2).mean(0)
    p = sigmoid(pooled[:,:,1])
    taylor = merged-p*(1-p)*variance/2
    third = (abs(r-center)**3).mean(0)/(36*np.sqrt(3.))
    gap = merged-mean
    check(np.all(gap>=-1.e-10) and np.all(gap<=variance/8+1.e-10)
          and np.all(abs(taylor-mean)<=third+1.e-10), "Jensen or Taylor inequality")
    return dict(members=members,mean=mean,merged=merged,taylor=taylor,logits=pooled,
                coef=coef,individual=raw,alignment=err,variance=variance,third=third)


def describe(v):
    return [float(a) for a in (v.min(),v.mean(),np.median(v),np.quantile(v,.95),v.max())]


def run(verify):
    old = read(R26/"metrics.json")
    check(read(OUT/"design.json")["arms"]==ARMS and old["design"]==digest(R26/"design.json")
          and old["code"]==digest(Path(__file__).with_name("round26_i1_scores.py"))
          and old["prior"]==digest(CONS/"metrics.json")
          and old["splits"]==np.asarray(SPLITS).tolist(), "R26 reference changed")
    data = inputs()
    x,mapping = dictionary(data["x"])
    negative = data["truth"][:,:C]==0
    area = data["area"]
    old_mean = old["names"].index("mean")
    previous = decode(old,"gates_hex")
    gates = np.zeros((len(SPLITS),len(ARMS),100,C),bool)
    gates[:,:2] = data["votes"][:,:2]
    cuts = np.zeros((len(SPLITS),3,5,4))
    coef = np.zeros((len(SPLITS),5,2,len(COLS)+1))
    err = np.zeros((len(SPLITS),5,2))
    errors = np.zeros((4,len(SPLITS),100,C))
    seen = np.zeros((len(SPLITS),100),np.int64)
    for h,k,tr,cal,te in schedule(data["fold"]):
        fit = fit_merge(data,tr,x,mapping)
        for j,member in enumerate(fit["members"]):
            _,g,cut = decide(member,area,negative,cal,te)
            same(cut,data["cuts"][h,j,k])
            check(np.array_equal(g,data["votes"][h,j,te]), "R26 member replay")
        for j,name in enumerate(ARMS[2:]):
            _,g,cut = decide(fit[name],area,negative,cal,te)
            gates[h,j+2,te] = g
            cuts[h,j,k] = cut
            if name=="mean":
                same(cut,old["cuts"][h][2][k])
                check(np.array_equal(g,previous[h,old_mean,te]),"R26 mean replay")
        coef[h,k] = fit["coef"]
        err[h,k] = fit["alignment"]
        errors[:,h,te] = np.stack([fit["merged"]-fit["mean"],fit["variance"]/8,
                                 abs(fit["taylor"]-fit["mean"]),fit["third"]])[:,te]
        seen[h,te] += 1
    check((seen==1).all() and np.all(cuts[:,1,:,0]>=cuts[:,0,:,0]), "Fold or cutoff")
    report = replay(data,gates,ARMS,[(3,2),(3,1),(3,0),(4,2),(4,1)])
    same(np.array(report["rows"])[:,:3],np.array(old["rows"])[:,[0,1,old_mean]])
    labels = ["gap","variance_over_eight","taylor_absolute_error","third_bound"]
    stats = {key:describe(v) for key,v in zip(labels,errors)}
    changes = {}
    for j,name in enumerate(ARMS[3:],3):
        before,after = gates[:,2],gates[:,j]
        shifts = cuts[:,j-2,:,0]-cuts[:,0,:,0]
        changes[name] = dict(cut_changed=(shifts!=0).sum(1).tolist(),
            cut_shift=describe(shifts),rejected=(before & ~after).sum((1,2)).tolist(),
            admitted=(~before & after).sum((1,2)).tolist())
    dims = [len(cols) for cols in mapping.values()]
    report.update(code=digest(Path(__file__)),design=digest(OUT/"design.json"),
        prior=digest(R26/"metrics.json"),splits=np.asarray(SPLITS).tolist(),seed=SEED,draws=DRAWS,
        features=COLS,indices=mapping,input_widths=dims,
        affine_multiplies=dict(mean=2*sum(dims),merged=2*len(COLS),centered32=64),
        coefficients=coef.tolist(),coef_axes=["split","fold","presence_or_recall","intercept_then_features"],
        fold=data["fold"].tolist(),cuts=cuts.tolist(),cut_order=ARMS[2:],
        alignment_max=err.max((0,1)).tolist(),heldout_count=int(errors[0].size),
        statistic_order=["min","mean","median","p95","max"],statistics=stats,
        maximum_excess=[float((errors[i]-errors[i+1]).max()) for i in (0,2)],changes=changes)
    if verify:
        same(report,read(OUT/"metrics.json"))
    else:
        write(OUT/"metrics.json",report)
    print("PASS R26 replay, 30 merged coefficient pairs, Jensen and Taylor bounds, bootstrap")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["score","verify"])
    run(parser.parse_args().mode=="verify")
