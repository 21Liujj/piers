"""Frozen multiscale removal experiment. Score from archived statistics on CPU."""
import argparse
from round16_i1_yaw import fit_gates
from round21_i1_control import (ROOT, CLIP, COMPETE, SPATIAL, PRIOR, REF, PREVIOUS,
    CLASSES, ACTIONS, SPLITS, C, CAPS, ROUTES, MODELS, WEIGHTS, SEED, DRAWS, Path, np,
    read, write, digest, check, same, features, margin, load_views, competition,
    evidence, fit_arms, evaluate, summary, ci, diffs)

OUT = ROOT/"results/round22/i1_scale"
SIZES = np.array([100, 200, 400])
ARMS = ["semantic31", "centered32", "mean", "s100", "s200", "s400", "compete", "joint"]
PAIRS = [(2,1), (2,5), (2,3), (2,4), (2,0), (7,6), (7,1), (7,2)]


def views(ids, area):
    anchor_n, anchor_m = load_views(ids, area, False)
    with np.load(OUT/"paired.npz", allow_pickle=False) as z, \
            np.load(CLIP/"paired.npz", allow_pickle=False) as old:
        check(z["ids"].tolist() == list(ids) and np.array_equal(z["sizes"], SIZES)
              and z["weights"].item() == WEIGHTS and z["source"].item() == digest(CLIP/"paired.npz")
              and z["code"].item() == digest(Path(__file__).with_name("round22_scale_extract.py")),
              "Unmatched crops or model")
        sim, n, x, y = (z[k] for k in ("sim", "n", "x0", "y0"))
        err = float(np.abs(sim[:, :, 2]-old["sim"][:, :, :2]).max())
        check(np.array_equal(x[:, :, 2], old["start"]) and np.array_equal(n[:, :, 2], anchor_n)
              and err < 2e-5, "R18 replay")
    check(sim.shape == (100, C, 3, 2, C) and sim.dtype == np.float32
          and np.isfinite(sim).all() and np.abs(sim).max() < 1.0001, "Scores")
    # Each larger square contains four disjoint candidate squares at the next size down.
    check(n.shape == x.shape == y.shape == (100, C, 3) and n.dtype == np.int64
          and np.all((x >= 0) & (x < 2048) & (y >= 0) & (y <= 400-SIZES))
          and np.all((n >= 0) & (n <= SIZES**2) & (n <= area[:, :, None]))
          and np.all((n > 0) == (area[:, :, None] > 0))
          and np.all(x[n == 0] == 0) and np.all(y[n == 0] == 0)
          and np.all(np.diff(n, axis=2) >= 0) and np.all(n[:, :, 1:] <= 4*n[:, :, :-1]),
          "Cyclic square support bounds")
    m = margin(sim.reshape(100, C, 6, C), anchor_n).reshape(100, C, 3, 2)
    d = m[:, :, :, 0]-m[:, :, :, 1]
    check(np.abs(d[:, :, 2]-anchor_m[:, :, 0]+anchor_m[:, :, 1]).max() <= 4*err+1e-10,
          "Margin replay")
    return n, d, err


def gates_for_scales(x, scale, rival, fold, counts, area):
    # R21 already fits the two fixed controls, one new variable, one old variable,
    # competition, and the joint arm. R16 adds the two standalone scales.
    base, cuts, _ = fit_arms(x, scale[:, :, 2], scale.mean(2), rival, fold, counts, area)
    single = [fit_gates(area, fold, x, counts, base[:, 1], cuts[:, 1], scale[:, :, j])
              for j in (0, 1)]
    def merge(a, k):
        return np.concatenate([a[:, :3], single[0][k][:, 1:2], single[1][k][:, 1:2], a[:, 3:]], 1)
    return merge(base, 0), merge(cuts, 1)


def decode(record, field):
    shape = record["gates_shape"]
    return np.unpackbits(np.frombuffer(bytes.fromhex(record[field]), np.uint8))[:np.prod(shape)].reshape(shape)


def compare(old, name, gates, alarms, cuts, rows):
    j = old["arms"].index(name)
    counts = {}
    for field, values in [("gates_hex", gates), ("alarms_hex", alarms)]:
        counts[field] = int((values != decode(old, field)[:, j]).sum())
    counts["max_abs_cut_change"] = float(np.abs(cuts-np.array(old["cuts"])[:, j]).max())
    counts["max_abs_metric_changes"] = np.abs(rows-np.array(old["rows"])[:, j]).max(0).tolist()
    return counts


def strata(group, area, n, tp):
    nz = group & (area > 0)
    return dict(queries=int(group.sum()), images=int(group.any(1).sum()),
                by_class=group.sum(0).tolist(), no_prediction=int((group & ~nz).sum()),
                area_eligible=int((group & (area >= 16)).sum()),
                no_raw_tp=int((group & (tp[:, :C] == 0)).sum()),
                median_coverage=np.median(n[nz]/area[nz, None], 0).tolist(),
                median_density=np.median(n[nz]/SIZES**2, 0).tolist())


def alarm_change(alarms, a, b):
    original, new = alarms[0, b], alarms[0, a]
    old_all, new_all = alarms[:, b].all(0), alarms[:, a].all(0)
    def names(which):
        return [f"{i:03d}_{CLASSES[c]}" for i,c in np.argwhere(which)]
    return dict(added=names(new & ~original), withdrawn=names(original & ~new),
                persistent_kept=names(old_all & new_all), persistent_lost=names(old_all & ~new_all),
                persistent_new=names(new_all & ~old_all))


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
    n, scale, err = views(ids, area)
    rival, _ = competition(ids, area, extra)
    tp, truth, pixels = book[:, ACTIONS.index("unchanged")].astype(np.int64).transpose(1, 0, 2)
    counts = np.stack([tp, pixels-tp, truth-tp], 1)[:, :, :C]
    with np.load(REF/"paired.npz", allow_pickle=False) as f:
        gates, cuts = gates_for_scales(x, scale, rival, f["fold"], counts, area)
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
                  extractor=digest(Path(__file__).with_name("round22_scale_extract.py")),
                  paired=digest(OUT/"paired.npz"), source_clip=digest(CLIP/"metrics.json"),
                  source_rival=digest(COMPETE/"metrics.json"), replay_max_abs_cosine=err,
                  arms=ARMS, splits=np.asarray(SPLITS).tolist(), classes=list(CLASSES[:C]),
                  sizes=SIZES.tolist(), seed=SEED, draws=DRAWS,
                  columns=ref["columns"]+["small", "large"], cuts=cuts.tolist(),
                  small=strata(small, area, n, tp), large=strata(large, area, n, tp),
                  gates_shape=list(gates.shape), gates_hex=np.packbits(gates).tobytes().hex())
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
    for i, parent, previous in ((0,clip,"semantic"), (1,clip,"centered"), (6,rival_ref,"compete"),
                                (5,clip,"removal")):
        audit = compare(parent, previous, gates[:,i], alarms[:,i], cuts[:,i], rows[:,i,:-2])
        if i == 5:
            report["replay_400"] = audit
        else:
            check(not audit["gates_hex"] and not audit["alarms_hex"]
                  and max(audit["max_abs_metric_changes"]) < 2e-7
                  and audit["max_abs_cut_change"] < 2e-7, "R13/R17 anchor")
    if verify:
        same(report, read(OUT/"metrics.json"))
        print("PASS R22 scales, R13/R17 gates, R18 crop replay, size strata and paired intervals")
    else:
        write(OUT/"metrics.json", report)
    print("R22 small queries", report["small"]["queries"], "mean minus centered",
          report["contrasts"]["mean-centered32"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["score", "verify"])
    run(p.parse_args().stage == "verify")
