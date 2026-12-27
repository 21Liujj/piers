"""Evaluate a fixed semantic-runner-up mixture on existing R17 and R18 evidence."""
import argparse
from round25_i1_consensus import decode, DIR, OUT as R25
from round22_i1_scale import alarm_change, compare
from round16_i1_yaw import fit_gates
from round21_i1_control import (ROOT, CLIP, COMPETE, SPATIAL, PRIOR, REF, PREVIOUS, CLASSES,
    ACTIONS, SPLITS, C, CAPS, ROUTES, MODELS, SEED, DRAWS, RIDGE, Path, np, read, write,
    digest, check, same, features, load_views, evidence, evaluate, summary, ci, diffs)

OUT = ROOT/"results/round28/i1_rival"
ARMS = ["semantic31", "centered32", "weighted", "removal", "top1", "uniform"]


def rivals(ids, area):
    n, margins = load_views(ids, area, False)
    with np.load(CLIP/"paired.npz", allow_pickle=False) as old, \
            np.load(COMPETE/"paired.npz", allow_pickle=False) as r:
        check(r["ids"].tolist() == list(ids) and np.array_equal(area, r["area"])
              and r["streams"].item() == old["streams"].item(), "Evidence mismatch")
        sim = old["sim"].astype(np.float64)
        # Sum all four text flags before assigning rival weights.
        counts = r["events"].sum(3, dtype=np.int64)
    check(counts.shape == (100,C,13) and counts.min() >= 0
          and not counts.diagonal(axis1=1, axis2=2).any()
          and np.array_equal(counts.sum(2), area), "Runner-up marginals")
    w = counts[:, :, :C]
    support = w.sum(2)
    alpha = w/support[:, :, None].clip(1)
    same(alpha.sum(2), (support > 0).astype(float))
    # Both views are of the crop defined by c, even when evaluating prompt k.
    d = sim[:, :, 0]-sim[:, :, 1]
    d[n == 0] = 0.
    own = d.diagonal(axis1=1, axis2=2)
    strongest = w.argmax(2)
    weighted = np.where(support > 0, own-(alpha*d).sum(2), 0.)
    top1 = np.where(support > 0, own-np.take_along_axis(d, strongest[:, :, None], axis=2)[:, :, 0], 0.)
    uniform = own-(d.sum(2)-own)/(C-1)
    weighted_direct = (w*(own[:, :, None]-d)).sum(2)/support.clip(1)
    same(weighted, weighted_direct)
    check(np.isfinite(weighted).all() and np.array_equal(area == 0, n == 0), "Feature layout")
    return (weighted, margins[:, :, 0]-margins[:, :, 1], top1, uniform), w, alpha


def unanimous(ids, positive, floor):
    design, ref = read(R25/"design.json"), read(R25/"metrics.json")
    check(ref["design"] == digest(R25/"design.json") and
          ref["code"] == digest(Path(__file__).with_name("round25_i1_consensus.py")), "R25 design")
    votes, order = [], []
    for k, folder in DIR.items():
        path = ROOT/("results/round"+k)/folder/"metrics.json"
        d = read(path)
        check(ref["refs"][k] == digest(path) and d["splits"] == np.asarray(SPLITS).tolist()
              and d["classes"] == list(CLASSES[:C]), "R25 decision sources")
        g = decode(d, "gates_hex")
        for name in design["sources"][k]:
            votes.append(g[:, d["arms"].index(name)])
            order.append(k+"_"+name)
    check(order == ref["models"] and len(votes) == 15, "Voter order")
    identical = np.stack(votes).all((0,1))
    neg, pos = identical & ~positive, identical & positive
    frozen = {(q["key"], q["query"]): q["lower_bound"] for q in ref["old13"] if q["locked"]}
    current = {(ids[i], CLASSES[c]): int(floor[i,c]) for i,c in np.argwhere(neg)}
    check(frozen == current and neg.sum() == ref["certified"] == 10
          and pos.sum() == ref["positive_unanimous"] == 591
          and floor[neg].min() >= 16 and floor[neg].sum() == 214898, "R25 cohorts")
    return neg, pos


def diagnostics(ids, gate, alarm, group):
    reject = ~gate & group
    def labels(mask):
        return [ids[i]+"/"+CLASSES[c] for i,c in np.argwhere(mask)]
    return dict(rejections=reject.sum((1,2)).tolist(), alarms=(alarm & group).sum((1,2)).tolist(),
                ever_rejected=labels(reject.any(0)), always_rejected=labels(reject.all(0)),
                first_rejected=labels(reject[0]))


def run(verify):
    check(read(OUT/"design.json")["arms"] == ARMS and RIDGE == 4, "R28 registration")
    sources = {d.name:digest(d/"metrics.json") for d in (CLIP, COMPETE, REF, R25, SPATIAL, PRIOR)}
    for d in (CLIP, COMPETE, REF):
        check(read(d/"metrics.json")["paired"] == digest(d/"paired.npz"), "Input digest")
    ref = read(REF/"metrics.json")
    clip = read(CLIP/"metrics.json")
    check(ref["spatial"] == digest(SPATIAL/"metrics.json")
          and read(SPATIAL/"metrics.json")["features"] == digest(SPATIAL/"features.npz")
          and clip["inputs"] == read(COMPETE/"metrics.json")["inputs"] == digest(REF/"metrics.json"),
          "Feature and control references")
    ids, owner, src, dst, mass, cells, _, choices, book, _, _ = evidence()
    with np.load(PREVIOUS/"counts.npz", allow_pickle=False) as f:
        areas = f["area"].astype(float)
    j = ROUTES.index("index10")
    area = areas.reshape(3, 100, C)[j]
    extra = features(ids, areas)[j]
    with np.load(PRIOR/"index10.npz", allow_pickle=False) as f:
        x = np.concatenate([f["features"], extra[:, :, :9], extra[:, :, 16:17]], 2)
    cols, rival_count, alpha = rivals(ids, area)
    tp, truth, pixels = book[:, ACTIONS.index("unchanged")].astype(np.int64).transpose(1,0,2)
    gt = truth[:, :C]
    counts = np.stack((tp,pixels-tp,truth-tp),1)[:, :, :C]
    with np.load(REF/"paired.npz", allow_pickle=False) as f:
        t = CAPS.index(20)
        idx = [MODELS.index(k) for k in ("confidence", "centered")]
        pre = f["index10_gates"][t][:,idx]
        limits = f["index10_cuts"][t][:,idx]
        fitted = [fit_gates(area, f["fold"], x, counts, pre[:,1], limits[:,1], v) for v in cols]
    gates = np.concatenate([pre]+[a[:,1:2] for a,_,_ in fitted], axis=1)
    cuts = np.concatenate([limits]+[b[:,1:2] for _,b,_ in fitted], axis=1)
    w = np.vstack([np.ones(100), np.random.default_rng(SEED).multinomial(100, np.full(100,.01), DRAWS)])
    use = choices["macro"]
    take = np.arange(len(owner))
    win, loss = cells[take,dst][use], cells[take,src][use]
    owner, src, dst, mass = (v[use] for v in (owner,src,dst,mass))
    def add(k, value):
        return np.bincount(owner*C+k, weights=value, minlength=100*C).astype(np.int64).reshape(100,C)
    floor = pixels[:, :C]-add(src,mass)
    locked, protected = unanimous(ids, gt > 0, floor)
    def assess(g, weights):
        active = g[owner,src] & g[owner,dst]
        a, p = tp.copy(), pixels.copy()
        a[:, :C] += add(dst,active*win)-add(src,active*loss)
        p[:, :C] += add(dst,active*mass)-add(src,active*mass)
        v, alarm = evaluate(a, truth, p, g, weights)
        check(np.all(p[:, :C] >= floor) and (a >= 0).all() and (a <= p).all() and (a <= truth).all()
              and np.array_equal(alarm[locked], g[locked])
              and not (alarm & ~((gt == 0) & g & (area >= 16))).any(), "Action or alarm drift")
        return v, alarm, 100*g*a[:, :C]/gt.clip(1)
    support = rival_count.sum(2)
    def stats(group):
        valid = group & (support > 0)
        return dict(queries=int(group.sum()), supported=int(valid.sum()),
                    mean_top_share=float(alpha.max(2)[valid].mean()),
                    eligible_pixels=int(support[group].sum()), pixels=int(area[group].sum()),
                    features_mean=[float(v[valid].mean()) for v in cols])
    ledger = dict(code=digest(Path(__file__)), design=digest(OUT/"design.json"), sources=sources,
                  arms=ARMS, classes=list(CLASSES[:C]), positive=(gt>0).sum(0).tolist(),
                  columns=ref["columns"], splits=np.asarray(SPLITS).tolist(), seed=SEED, draws=DRAWS,
                  gates_hex=np.packbits(gates).tobytes().hex(), gates_shape=list(gates.shape),
                  cuts=cuts.tolist(), coefficients=np.stack([b for _,_,b in fitted],1).tolist(),
                  support={k:stats(g) for k,g in (("all",gt>=0),("positive_area16",(gt>0)&(area>=16)),
                           ("negative_area16",(gt==0)&(area>=16)),("locked10",locked),("positive591",protected))})
    rows, alarms, rec = [], [], []
    for h, split in enumerate(gates):
        values = [assess(g, w if h==0 else w[:1]) for g in split]
        rows.append([[int(al.sum())]+[float(v[k][0]) for k in ref["columns"][1:]]
                     for v,al,_ in values])
        alarms.append([al for _,al,_ in values])
        rec.append([(r.sum(0)/(gt>0).sum(0)).tolist() for _,_,r in values])
        if h == 0:
            ledger["primary"], ledger["contrasts"] = {}, {}
            for i,(v,al,r) in enumerate(values):
                result = summary(v, al, split[i], truth)
                if i in (0,1,3):
                    old = clip["primary"][clip["arms"][i if i<2 else 2]]
                    same(result, {k:old[k] for k in result})
                result["recall_by_class"] = rec[0][i]
                ledger["primary"][ARMS[i]] = result
                if i != 2:
                    ledger["contrasts"][ARMS[i]] = diffs(values[2][0],v)
            delta = w@(values[2][2]-values[1][2])/(w@(gt>0)).clip(1)
            ledger["class_delta"] = {k:ci(delta[:,c]) for c,k in enumerate(CLASSES[:C])}
    rows, alarms = np.array(rows), np.array(alarms)
    for i, name in ((0,"semantic"),(1,"centered"),(3,"removal")):
        audit = compare(clip,name,gates[:,i],alarms[:,i],cuts[:,i],rows[:,i])
        check(not audit["gates_hex"] and not audit["alarms_hex"] and audit["max_abs_cut_change"] < 2e-7
              and max(audit["max_abs_metric_changes"]) < 2e-7, "R18 control "+name)
    ledger.update(rows=rows.tolist(), mean=rows.mean(0).tolist(),
                  alarms_hex=np.packbits(alarms).tobytes().hex(), class_recall_by_split=rec,
                  class_alarms_by_split=alarms.sum(2).tolist(),
                  persistent_by_class=alarms.all(0).sum(1).tolist(),
                  alarm_changes={k:alarm_change(alarms,2,i) for i,k in enumerate(ARMS) if i!=2},
                  cohorts={key:{name:diagnostics(ids,gates[:,i],alarms[:,i],group)
                           for i,name in enumerate(ARMS)} for key,group in
                           (("locked10",locked),("positive591",protected))},
                  locked_cases={ids[i]+"/"+CLASSES[c]:dict(area_floor=int(floor[i,c]),
                      top=CLASSES[alpha[i,c].argmax()], share=float(alpha[i,c].max()),
                      features=[float(z[i,c]) for z in cols], accepted=gates[:,:,i,c].astype(int).tolist())
                      for i,c in np.argwhere(locked)})
    if verify:
        same(ledger, read(OUT/"metrics.json"))
        print("PASS R28 semantic rival features, R13/R18 controls, R25 cohorts and paired intervals")
    else:
        write(OUT/"metrics.json",ledger)
    print(ledger["contrasts"]["centered32"])
    print([ledger["cohorts"][k]["weighted"]["rejections"] for k in ("locked10","positive591")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["score", "verify"])
    run(parser.parse_args().stage == "verify")
