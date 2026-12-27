"""R26 continuous fusion of the exact R25 arms. No new encoder inference."""
import argparse
from round25_i1_consensus import DIR, decode, OUT as CONS
from round24_i1_adaptive import (ROOT, PRIOR, REF, PREVIOUS, Path, read, write, check, same,
    digest, np, SPLITS, SEED, DRAWS, ROUTES, C, CLASSES, ACTIONS, evidence, features, views,
    adaptive, competition, load_views, evaluate, diffs)
from round21_i1_control import controls, predict, calibrate

OUT = ROOT/"results/round26/i1_scores"
ARMS = ["semantic31","centered32","majority","mean","median"]
FIELDS = ["alarms","positive_recall","mask11","miou13","fp","tp"]


def inputs():
    ids, owner, src, dst, mass, cells, _, choices, book, _, _ = evidence()
    j = ROUTES.index("index10")
    with np.load(PREVIOUS/"counts.npz",allow_pickle=False) as z:
        areas = z["area"].astype(float)
    area = areas.reshape(3,100,C)[j]
    extra = features(ids,areas)[j]
    with np.load(PRIOR/"index10.npz",allow_pickle=False) as z:
        x = np.concatenate([z["features"],extra[:,:,:9],extra[:,:,16:17]],2)
    with np.load(REF/"paired.npz",allow_pickle=False) as z:
        fold = z["fold"]
    n, scale, _ = views(ids,area)
    _, _, adapt, _ = adaptive(ids,area,n)
    rival, _ = competition(ids,area,extra)
    n_full, m = load_views(ids,area,False)
    ctrl, removal, _, _, _ = controls(ids,n_full,m)
    sem = x[:,:,:31]
    def append(base,*cols):
        return np.concatenate([base]+[c[:,:,None] for c in cols],axis=2)
    designs = {
        "24_semantic31":sem, "24_centered32":x, "24_adaptive":append(x,adapt),
        "24_removal":append(x,removal), "24_mean":append(x,scale.mean(2)),
        "24_compete":append(x,rival), "24_joint":append(x,rival,adapt),
        "22_s100":append(x,scale[:,:,0]), "22_s200":append(x,scale[:,:,1]),
        "22_joint":append(x,rival,scale.mean(2)), "21_control":append(x,ctrl),
        "21_joint":append(x,rival,ctrl), "18_semantic_removal":append(sem,removal),
        "18_full":append(x,m[:,:,0]), "18_only":append(x,m[:,:,2])}
    tp,truth,pixels = book[:,ACTIONS.index("unchanged")].astype(np.int64).transpose(1,0,2)
    counts = np.stack([tp,pixels-tp,truth-tp],1)[:,:,:C]
    plan = read(CONS/"design.json")
    ref = read(CONS/"metrics.json")
    prior_g, prior_c = [],[]
    check(ref["models"]==list(designs) and ref["design"]==digest(CONS/"design.json"),"Models")
    for k,folder in DIR.items():
        p = ROOT/("results/round"+k)/folder
        d = read(p/"metrics.json")
        check(digest(p/"metrics.json")==ref["refs"][k] and digest(p/"paired.npz")==d["paired"]
              and d["splits"]==np.asarray(SPLITS).tolist(),"Previous summary")
        with np.load(p/"paired.npz",allow_pickle=False) as f:
            check(list(ids)==f["ids"].tolist(),"Sample order")
        for name in plan["sources"][k]:
            i = d["arms"].index(name)
            prior_g.append(decode(d,"gates_hex")[:,i])
            prior_c.append(np.array(d["cuts"])[:,i])
    votes,cuts = np.stack(prior_g,1),np.stack(prior_c,1)
    unanimous = votes.all((0,1))
    pos = truth[:,:C]>0
    locked = unanimous & ~pos
    known = unanimous & pos
    check(locked.sum()==10 and known.sum()==591 and
          {(ids[i],CLASSES[c]) for i,c in np.argwhere(locked)}==
          {(r["key"],r["query"]) for r in ref["old13"] if r["locked"]},"R25 subgroups")
    use = choices["macro"]
    win,loss = cells[np.arange(len(owner)),dst][use],cells[np.arange(len(owner)),src][use]
    exchange = tuple(v[use] for v in (owner,src,dst,mass))+(win,loss)
    return dict(ids=ids,x=designs,fold=fold,area=area,counts=counts,truth=truth,tp=tp,
                pixels=pixels,exchange=exchange,locked=locked,known=known,votes=votes,cuts=cuts)


def schedule(fold):
    for h,(a,b) in enumerate(SPLITS):
        for k in range(5):
            test = fold==k
            cal = (fold==(k+a)%5)|(fold==(k+b)%5)
            train = ~(test|cal)
            check((train.sum(),cal.sum(),test.sum())==(40,40,20) and not (test&cal).any(),"Folds")
            yield h,k,train,cal,test


def decide(raw,area,negative,cal,test):
    score = raw.round(7)
    cut = calibrate(score[cal],area[cal],negative[cal],20,True)
    keep = (area[test]>=16)&(score[test]>cut[0])
    return score[test],keep,cut


def fuse(data):
    fold,area,counts = (data[k] for k in ("fold","area","counts"))
    negative = data["truth"][:,:C]==0
    scores = np.zeros((6,4,100,C))
    gates = np.zeros((6,5,100,C),bool)
    cuts = np.zeros((6,4,5,4))
    gates[:,:2] = data["votes"][:,:2]
    gates[:,2] = data["votes"].sum(1)>=8
    for h,k,tr,cal,te in schedule(fold):
        members = np.stack([predict(x,tr,counts[tr])[1] for x in data["x"].values()])
        for i,v in enumerate(members):
            _,g,c = decide(v,area,negative,cal,te)
            same(c,data["cuts"][h,i,k])
            check(np.array_equal(g,data["votes"][h,i,te]),"Member calibration or replay")
        for j,v in enumerate((members[0],members[1],members.mean(0),np.median(members,axis=0))):
            score,g,c = decide(v,area,negative,cal,te)
            scores[h,j,te] = score
            cuts[h,j,k] = c
            if j>=2:
                gates[h,j+1,te] = g
    return scores,gates,cuts


def assess(data,g,weights):
    owner,src,dst,mass,win,loss = data["exchange"]
    active = g[owner,src]&g[owner,dst]
    def add(idx,q):
        return np.bincount(owner*C+idx,weights=active*q,minlength=100*C).reshape(100,C).astype(np.int64)
    a,p = data["tp"].copy(),data["pixels"].copy()
    a[:,:C] += add(dst,win)-add(src,loss)
    p[:,:C] += add(dst,mass)-add(src,mass)
    check(np.all(a>=0) and np.all(a<=p) and np.all(a<=data["truth"]),"Macro exchange")
    vals,alarm = evaluate(a,data["truth"],p,g,weights)
    row = [int(alarm.sum())]+[float(vals[k][0]) for k in FIELDS[1:]]
    return row,vals,alarm


def replay(data,gates,names,contrasts):
    w = np.vstack([np.ones(100),np.random.default_rng(SEED).multinomial(100,np.full(100,.01),DRAWS)])
    rows,alarms = [],[]
    for h,split in enumerate(gates):
        results = [assess(data,g,w if h==0 else w[:1]) for g in split]
        rows.append([r[0] for r in results])
        alarms.append([r[2] for r in results])
        if h==0:
            paired = {names[i]+"-"+names[j]:diffs(results[i][1],results[j][1]) for i,j in contrasts}
    arr = np.array(rows)
    old = read(CONS/"metrics.json")
    same(arr[:,:2],np.array(old["rows"])[:,:2])
    success = (arr[:,:,0]<arr[:,1:2,0])&(arr[:,:,1]>=arr[:,1:2,1])
    return dict(names=names,columns=FIELDS,rows=rows,mean=arr.mean(0).tolist(),contrasts=paired,
                successes=success.sum(0).tolist(),gates_shape=list(gates.shape),
                gated_out_591=((~gates)&data["known"]).sum((2,3)).tolist(),
                alarms_10=(np.array(alarms)&data["locked"]).sum((2,3)).tolist(),
                gates_hex=np.packbits(gates).tobytes().hex())


def threshold_cost(data,scores):
    # Diagnostic only. No value from this routine feeds any predictor or threshold.
    fold,neg,pos = data["fold"],data["locked"],data["known"]
    per_case,totals = {},np.zeros(scores.shape[:2],np.int64)
    for k in range(5):
        same_fold = (fold==k)[:,None]
        target = same_fold & neg
        if not target.any():
            continue
        pv = scores[:,:,same_fold&pos]
        totals += (pv<=scores[:,:,target].max(2,keepdims=True)).sum(2)
        for i,c in np.argwhere(target):
            val = scores[:,:,i,c]
            per_case[data["ids"][i]+"_"+CLASSES[c]] = dict(fold=k,n=int(pv.shape[2]),
                lower_or_equal=(pv<=val[:,:,None]).sum(2).tolist(),score=val.tolist())
    return dict(score_order=["semantic31","centered32","mean","median"],
                losses_to_reject_all=totals.tolist(),cases=per_case)


def main(verify):
    data = inputs()
    scores,gates,cuts = fuse(data)
    report = replay(data,gates,ARMS,[(3,0),(3,1),(3,2),(4,1)])
    same(np.array(report["rows"])[:,2],np.array(read(CONS/"metrics.json")["rows"])[:,2])
    report.update(design=digest(OUT/"design.json"),code=digest(Path(__file__)),
                  prior=digest(CONS/"metrics.json"),splits=np.asarray(SPLITS).tolist(),
                  cuts=cuts.tolist(),diagnosis=threshold_cost(data,scores),seed=SEED,draws=DRAWS)
    if verify:
        same(report,read(OUT/"metrics.json"))
    else:
        write(OUT/"metrics.json",report)
    print("PASS 450 member calibrations, 99,000 binary decisions, scores and paired comparisons")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["score","verify"])
    main(parser.parse_args().mode=="verify")
