"""Dice selection before CLIP. Score from archived statistics on CPU."""
import argparse
from round16_i1_yaw import fit_gates
from round21_i1_control import (ROOT, CLIP, COMPETE, SPATIAL, PRIOR, REF, PREVIOUS,
    CLASSES, ACTIONS, SPLITS, C, CAPS, ROUTES, MODELS, WEIGHTS, SEED, DRAWS, Path, np,
    read, write, digest, check, same, features, margin, load_views, competition,
    evidence, fit_arms, evaluate, summary, ci, diffs)

from round22_i1_scale import OUT as SCALE, views, SIZES, strata, compare, alarm_change

OUT = ROOT/"results/round24/i1_adaptive"
ARMS = ["semantic31", "centered32", "adaptive", "removal", "mean", "compete", "joint"]
PAIRS = [(2,1), (2,0), (2,3), (2,4), (6,5), (6,1), (6,2)]


def adaptive(ids, area, n):
    den = area.astype(np.int64)[:, :, None]+SIZES**2
    best = np.zeros(area.shape, np.int64)
    i, c = np.arange(100)[:, None], np.arange(C)[None, :]
    # Integer cross-products and a strict update preserve the earlier scale on ties.
    for k in (1, 2):
        improve = n[:, :, k]*den[i,c,best] > n[i,c,best]*den[:, :, k]
        best[improve] = k
    check(np.array_equal(best, (2*n/den).argmax(2)) and not best[area == 0].any(),
          "Scale decision")
    chosen = n[i,c,best]
    with np.load(OUT/"paired.npz", allow_pickle=False) as z, \
            np.load(SCALE/"paired.npz", allow_pickle=False) as old:
        sim = z["sim"]
        check(z["ids"].tolist() == list(ids) and z["weights"].item() == WEIGHTS
              and z["source"].item() == digest(SCALE/"paired.npz")
              and z["code"].item() == digest(Path(__file__).with_name("round24_adaptive_extract.py"))
              and np.array_equal(z["area"], area) and np.array_equal(z["n"], chosen)
              and np.array_equal(z["choice"], best) and z["choice"].dtype == np.int64,
              "Frozen scale, support or input changed")
        check(sim.shape == (100,C,2,C) and sim.dtype == np.float32 and np.isfinite(sim).all()
              and np.abs(sim).max() <= 1.0001, "Invalid CLIP tensor")
        err = float(np.abs(sim-old["sim"][i,c,best]).max())
        check(err < 2e-5, "R22 selected views")
    m = margin(sim, chosen)
    return best, chosen, m[:, :, 0]-m[:, :, 1], err


def scale_summary(best, n, area, group):
    valid = group & (area > 0)
    width = SIZES[best[valid]]
    hit, count = n[valid], area[valid]
    return dict(selected=np.bincount(best[group], minlength=3).tolist(),
                nonempty=int(valid.sum()), count=int(group.sum()),
                median_density=float(np.median(hit/width**2)),
                median_coverage=float(np.median(hit/count)),
                mean_dice=float((2*hit/(count+width**2)).mean()))


def run(verify):
    check(read(OUT/"design.json")["arms"] == ARMS, "Fixed arm order")
    clip, rival_ref, ref = [read(folder/"metrics.json") for folder in (CLIP, COMPETE, REF)]
    for folder, meta in [(CLIP,clip), (COMPETE,rival_ref), (REF,ref)]:
        check(digest(folder/"paired.npz") == meta["paired"], "Reference archive")
    check(ref["spatial"] == digest(SPATIAL/"metrics.json")
          and read(SPATIAL/"metrics.json")["features"] == digest(SPATIAL/"features.npz")
          and clip["inputs"] == rival_ref["inputs"] == digest(REF/"metrics.json"), "Source protocol")
    ids, owner, src, dst, mass, cells, _, choices, book, _, _ = evidence()
    j = ROUTES.index("index10")
    with np.load(PREVIOUS/"counts.npz", allow_pickle=False) as f:
        areas = f["area"].astype(float)
        area = areas.reshape(3, 100, C)[j]
    extra = features(ids, areas)[j]
    with np.load(PRIOR/"index10.npz", allow_pickle=False) as f:
        x = np.concatenate([f["features"], extra[:, :, :9], extra[:, :, 16:17]], 2)
    prior = read(SCALE/"metrics.json")
    check(prior["paired"] == digest(SCALE/"paired.npz") and
          prior["code"] == digest(Path(__file__).with_name("round22_i1_scale.py")), "R22 reference")
    n, scale, _ = views(ids, area)
    best, chosen, z_adapt, err = adaptive(ids, area, n)
    _, old = load_views(ids, area, False)
    rival, _ = competition(ids, area, extra)
    tp, truth, pixels = book[:, ACTIONS.index("unchanged")].astype(np.int64).transpose(1, 0, 2)
    counts = np.stack([tp, pixels-tp, truth-tp], 1)[:, :, :C]
    with np.load(REF/"paired.npz", allow_pickle=False) as f:
        base, thresholds, _ = fit_arms(x, old[:, :, 0]-old[:, :, 1], z_adapt,
                                       rival, f["fold"], counts, area)
        multi, cal, _ = fit_gates(area, f["fold"], x, counts, base[:, 1],
                                  thresholds[:, 1], scale.mean(2))
        gates = np.concatenate([base[:, :4], multi[:, 1:], base[:, 4:]], 1)
        cuts = np.concatenate([thresholds[:, :4], cal[:, 1:], thresholds[:, 4:]], 1)
        for i, name in enumerate(("confidence", "centered")):
            same(gates[:, i], f["index10_gates"][CAPS.index(20), :, MODELS.index(name)])
            same(cuts[:, i], f["index10_cuts"][CAPS.index(20), :, MODELS.index(name)])
    # Ground-truth size is used only after fitting, calibration and prediction.
    gt = truth[:, :C]
    small, large = (gt > 0) & (gt <= 1600), gt > 1600
    check(np.sum(small | large) == 869, "Positive denominator")
    w = np.vstack([np.ones(100), np.random.default_rng(SEED).multinomial(100, np.full(100, .01), DRAWS)])
    use = choices["macro"]
    win, loss = cells[np.arange(len(owner)), dst][use], cells[np.arange(len(owner)), src][use]
    owner, src, dst, mass = (v[use] for v in (owner, src, dst, mass))
    def assess(gate, weights):
        active = gate[owner, src] & gate[owner, dst]
        def add(k, qty):
            return np.bincount(owner*C+k, weights=active*qty, minlength=100*C).reshape(100,C).astype(np.int64)
        a, p = tp.copy(), pixels.copy()
        a[:, :C] += add(dst, win)-add(src, loss)
        p[:, :C] += add(dst, mass)-add(src, mass)
        vals, alarms = evaluate(a, truth, p, gate, weights)
        check((a >= 0).all() and (a <= p).all() and (a <= truth).all()
              and not (alarms & ~((gt == 0) & gate & (area >= 16))).any(), "Gate and exchange")
        recall = 100*gate*a[:, :C]/gt.clip(1)
        for key, group in (("small",small), ("large",large)):
            den = weights@group.sum(1)
            check(den.min() > 0, "Empty size group")
            vals[key] = (weights@(recall*group).sum(1))/den
        return vals, alarms, recall
    report = dict(code=digest(Path(__file__)), design=digest(OUT/"design.json"),
                  extractor=digest(Path(__file__).with_name("round24_adaptive_extract.py")),
                  paired=digest(OUT/"paired.npz"), source_clip=digest(CLIP/"metrics.json"),
                  source_rival=digest(COMPETE/"metrics.json"), replay_max_abs_cosine=err,
                  arms=ARMS, splits=np.asarray(SPLITS).tolist(), classes=list(CLASSES[:C]),
                  sizes=SIZES.tolist(), seed=SEED, draws=DRAWS,
                  columns=ref["columns"]+["small", "large"], cuts=cuts.tolist(),
                  small=strata(small, area, n, tp), large=strata(large, area, n, tp),
                  gates_shape=list(gates.shape), gates_hex=np.packbits(gates).tobytes().hex())
    report["reference"] = digest(SCALE/"metrics.json")
    report["selection"] = {name:scale_summary(best, chosen, area, group) for name, group in
        (("all",np.ones_like(small)), ("small",small), ("large",large), ("negative",gt==0),
         ("eligible",area>=16))}
    rows, alarms, passed, nonzero = [], [], [], []
    for h, split in enumerate(gates):
        values = [assess(gate, w if h == 0 else w[:1]) for gate in split]
        rows.append([[int(al.sum())]+[float(v[k][0]) for k in report["columns"][1:]]
                     for v, al, _ in values])
        alarms.append([al for _,al,_ in values])
        passed.append((split & small).sum((1,2)).tolist())
        nonzero.append([int(((r > 0) & small).sum()) for _,_,r in values])
        if h:
            continue
        report["primary"] = {}
        for i, (vals, al, r) in enumerate(values):
            item = summary(vals, al, split[i], truth)
            if i < 2:
                same(item, ref["profiles"]["index10"]["20"]["primary"][["confidence","centered"][i]])
            # R15's historical 'small' uses <1024; overwrite both fields consistently.
            item.update(small_passed=passed[0][i], small_total=int(small.sum()),
                        small_nonzero=nonzero[0][i], recall_by_class=(r.sum(0)/(gt>0).sum(0)).tolist())
            item["metrics"].update(small=ci(vals["small"]), large=ci(vals["large"]))
            report["primary"][ARMS[i]] = item
        diff = values[2][2]-values[1][2]
        per_class = (w@diff)/(w@(gt>0)).clip(1)
        report["class_delta"] = {k:ci(per_class[:, j]) for j,k in enumerate(CLASSES[:C])}
        report["small_changes"] = {f"{i:03d}_{CLASSES[j]}":float(diff[i,j])
                                   for i,j in np.argwhere(small & (diff != 0))}
        report["contrasts"] = {}
        for a,b in PAIRS:
            va, vb = values[a][0], values[b][0]
            delta = diffs(va, vb)
            delta.update({k:ci(va[k]-vb[k]) for k in ("small", "large")})
            report["contrasts"][ARMS[a]+"-"+ARMS[b]] = delta
    rows, alarms = np.asarray(rows), np.asarray(alarms)
    report.update(rows=rows.tolist(), mean=rows.mean(0).tolist(), small_passed=passed,
                  small_nonzero=nonzero, alarms_hex=np.packbits(alarms).tobytes().hex(),
                  persistent_by_class=alarms.all(0).sum(1).tolist(),
                  alarm_changes={ARMS[a]+"-"+ARMS[b]:alarm_change(alarms,a,b) for a,b in PAIRS})
    for i, parent, previous in ((0,clip,"semantic"), (1,clip,"centered"), (5,rival_ref,"compete"),
                                (3,clip,"removal"), (4,prior,"mean")):
        subset = rows[:,i] if i == 4 else rows[:,i,:-2]
        audit = compare(parent, previous, gates[:,i], alarms[:,i], cuts[:,i], subset)
        check(not audit["gates_hex"] and not audit["alarms_hex"]
              and max(audit["max_abs_metric_changes"]) < 2e-7
              and audit["max_abs_cut_change"] < 2e-7, "R13/R17/R18/R22 anchors")
    if verify:
        same(report, read(OUT/"metrics.json"))
        print("PASS R24 exact Dice decisions, CLIP replay, frozen controls and paired intervals")
    else:
        write(OUT/"metrics.json", report)
    print("Selection", report["selection"]["all"], "adaptive minus centered",
          report["contrasts"]["adaptive-centered32"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["score", "verify"])
    run(p.parse_args().stage == "verify")
