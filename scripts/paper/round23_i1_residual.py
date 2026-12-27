"""One exploratory change to the frozen d18 query gate. CPU, NumPy only."""
import argparse
from pathlib import Path

import numpy as np
import round19_i1_domain as real
import round20_i1_wild as wild
from round13_i1 import calibrate, check, predict, read, digest, write, same, RIDGE

OUT = real.ROOT/"results/round23/i1_residual"
DESIGN = "07b7eae7485e4cb5be06c5cc1ea72a3c3c12fb29acf746256ad0a2174134148a"
ARMS = ["all", "geometry", "removal", "residual"]
SEED, DRAWS = 1234, 10000


def design(x, mean, std):
    return np.column_stack([np.ones(len(x)), (x-mean)/std])


def reparameterize(g, z, r, beta, original, revised):
    """Change raw standardized CLIP coordinates to standardized residuals and back."""
    raw, res = [np.split(np.asarray(v), [18, 36, 55]) for v in (original, revised)]
    m, s = raw[:2]
    u, t = res[:2]
    same(m[:17], u[:17])
    same(s[:17], t[:17])
    gamma = beta.copy()
    gamma[0] += u[-1]-m[-1]
    gamma /= s[-1]
    scale = t[-1]/s[-1]
    transform = np.eye(19)
    transform[:-1, -1], transform[-1, -1] = gamma, scale
    full = design(np.column_stack([g, z]), m, s)
    projected = design(np.column_stack([g, r]), u, t)
    np.testing.assert_allclose(projected@transform, full, atol=2e-11, rtol=0)
    result = dict(scale=float(scale), gamma=gamma.tolist())
    for i, name in enumerate(("presence", "recall"), start=2):
        a, b = raw[i], res[i]
        ab, ba = transform@a, np.linalg.solve(transform, b)
        err = max(abs(projected@ab-full@a).max(), abs(full@ba-projected@b).max())
        check(err < 2e-10, "Logits changed under equivalent parameterization")
        def penalty(v):
            return float(RIDGE*.5*(v[1:]@v[1:]))
        result[name] = dict(max_logit_error=float(err),
                            raw_penalty=penalty(a), raw_in_residual_basis=penalty(ab),
                            residual_penalty=penalty(b), residual_in_raw_basis=penalty(ba),
                            residual_weight=float(b[-1]), raw_weight=float(a[-1]))
    return result


def freeze():
    rows, part, names, area, x, m = real.inputs()
    base, prior, h = real.fit_source([r["key"] for r in rows], area, x, m)
    wr = wild.manifest()
    with np.load(wild.OUT/"paired.npz", allow_pickle=False) as data:
        wa, wx, wm = wild.features(data, wr)
    old_wild = wild.decisions(wa, wx, wm, prior)
    # Source training, calibration and application are separate masks.
    src = slice(80, 180)
    train = np.zeros(666, bool)
    train[src] = np.asarray(prior["folds"]) < 3
    cal = ~train[src]
    check(RIDGE == 4 and train.sum() == 60 and cal.sum() == 40
          and np.all(part[src] == "dense"), "Source cohort")
    area = np.concatenate([area, wa])
    g = np.concatenate([x, wx]).reshape(-1, 17)
    z = np.concatenate([m[:, :, 0]-m[:, :, 1], wm[:, :, 0]-wm[:, :, 1]]).ravel()
    fit = np.repeat(train, 11)
    X = design(g, g[fit].mean(0), g[fit].std(0).clip(.001))
    beta, _, rank, _ = np.linalg.lstsq(X[fit], z[fit], rcond=1e-12)
    r = z-X@beta
    err = np.max(abs(X[fit].T@r[fit]))/fit.sum()
    check(err < 1e-11 and np.isfinite(r).all(), "Normal equations")
    truth, px = h.sum(2), h.sum(1)
    tp = h.diagonal(axis1=1, axis2=2)
    counts = np.stack([tp, px-tp, truth-tp], 1)[:, :, :11]
    extra = np.column_stack([g, r]).reshape(666, 11, 18)
    _, score, _, params = predict(extra, train, counts[~cal])
    score = score.round(7)
    cut = calibrate(score[src][cal], area[src][cal], truth[cal, :11] == 0, 20, True)
    check(cut[1] == 93 and cut[3] == 9, "Calibration support")
    transformed = reparameterize(g, z, r, beta, prior["coefficients"]["removal"], params)
    idx = [real.ARMS.index(k) for k in ARMS[:-1]]
    old = np.concatenate([base[idx], old_wild[idx]], axis=1)
    gates = np.concatenate([old, ((area >= 16) & (score > cut[0]))[None]])
    gates.setflags(write=False)
    summary = dict(beta=beta.tolist(), rank=int(rank), max_moment=float(err),
                   raw_sd=float(z[fit].std()), residual_sd=float(r[fit].std()),
                   r2=float(1-r[fit].var()/z[fit].var()), parameters=params.tolist(),
                   transform=transformed, cut=cut, gates_shape=list(gates.shape),
                   gates_hex=np.packbits(gates).tobytes().hex())
    return summary, names, part, gates, wr, wa, prior


def target_counts(wr, wa, prior, gates):
    a, b = read(real.OUT/"metrics.json"), read(wild.OUT/"metrics.json")
    for src, old, file in ((real.OUT, a, "round19_i1_domain"), (wild.OUT, b, "round20_i1_wild")):
        check(old["code"] == wild.script(file) and old["design"] == digest(src/"design.json")
              and all(v == wild.script(k) for k, v in old["sources"].items()), "Input sources")
    check(a["features"] == digest(real.OUT/"paired.npz")
          and a["counts"] == digest(real.VISUAL/"paired.npz")
          and b["paired"] == digest(wild.OUT/"paired.npz")
          and b["source"] == digest(real.OUT/"metrics.json"), "Input archives")
    same(prior, a["fit"])
    wild_gates = gates[:3, 266:]
    saved = np.unpackbits(np.frombuffer(bytes.fromhex(b["gates_hex"]), dtype=np.uint8))
    saved = saved[:int(np.prod(b["gates_shape"]))].reshape(b["gates_shape"])
    check(np.array_equal(wild_gates, saved[[b["gate_order"].index(k) for k in ARMS[:-1]]]),
          "WildPASS frozen decisions")
    with np.load(real.VISUAL/"paired.npz", allow_pickle=False) as f:
        syn = f["hist"][:, 0]
    with np.load(wild.OUT/"paired.npz", allow_pickle=False) as f:
        wh = wild.counts(f, wr, wa)
    return a, b, syn, wh


def report(h, gates, w, classes, old, wildpass=False):
    """Retain the full confusion to include all prediction and truth alternatives."""
    n = len(classes)
    truth, pixels = h.sum(2)[:, :n], h.sum(1)[:, :n]
    tp = h.diagonal(axis1=1, axis2=2)[:, :n]
    pos = truth > 0
    total = w@truth
    positive, negative = w@pos.sum(1), w@(~pos).sum(1)
    z = dict(images=len(h), classes=classes, positives=pos.sum(0).tolist(),
             negatives=(~pos).sum(0).tolist(), no_negative_draws=int((negative == 0).sum()),
             metrics={}, by_class={}, delta={}, changed={})
    series, alarms = {}, {}
    for k, keep in zip(ARMS, gates[:, :, :n]):
        alarm = (~pos) & keep & (pixels >= 16)
        hit, false = tp*keep, (pixels-tp)*keep
        a, b = w@hit, w@false
        recall = hit/truth.clip(1)
        err = w@alarm.sum(1)
        iou = wild.ratio(a, total+b)
        series[k] = dict(alarms=err, negative_fpr=wild.ratio(err, negative),
                         positive_recall=wild.ratio(w@recall.sum(1), positive),
                         macro_iou=iou.mean(1), tp=a.sum(1), fp=b.sum(1))
        alarms[k] = alarm
        z["metrics"][k] = {key:wild.interval(v) for key, v in series[k].items()}
        z["by_class"][k] = dict(alarms=alarm.sum(0).tolist(), iou=iou[0].tolist(),
            positive_recall=(100*recall.sum(0)/pos.sum(0)).tolist(),
            tp=hit.sum(0).tolist(), fp=false.sum(0).tolist())
        if k != "residual":
            prev = old["arms"][k] if wildpass else old["arms"][k]["metrics"]
            for key, est in z["metrics"][k].items():
                same(est, prev["mask11" if not wildpass and key == "macro_iou" else key])
    for j, k in enumerate(ARMS[:-1]):
        z["delta"][k] = {field:wild.interval(value-series[k][field])
                         for field, value in series["residual"].items()}
        before, after = gates[j, :, :n], gates[-1, :, :n]
        z["changed"][k] = dict(alarms_added=(alarms["residual"] & ~alarms[k]).sum(0).tolist(),
                              alarms_removed=(alarms[k] & ~alarms["residual"]).sum(0).tolist(),
                              positive_added=(pos & after & ~before).sum(0).tolist(),
                              positive_removed=(pos & before & ~after).sum(0).tolist())
    d = z["delta"]["geometry"]
    z["point_criterion"] = bool(d["alarms"][0] <= 0 and d["positive_recall"][0] >= 0)
    return z


def run(verify):
    check(real.stamp(OUT/"design.json") == DESIGN and read(OUT/"design.json")["arms"] == ARMS,
          "Fixed design")
    fitted, classes, part, gates, wr, wa, prior = freeze()
    a, b, syn, wh = target_counts(wr, wa, prior, gates)
    def weights(rng, n):
        return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), DRAWS)])
    rng = np.random.default_rng(SEED)
    w = {"syn":weights(rng, 80), "replica":weights(rng, 86)}
    w["pooled"] = np.hstack((w["syn"], w["replica"]))
    results = dict(design=DESIGN, code=real.stamp(Path(__file__)), arms=ARMS,
                   seed=SEED, draws=DRAWS, source19=digest(real.OUT/"metrics.json"),
                   source20=digest(wild.OUT/"metrics.json"), fit=fitted, domains={})
    metrics = results["domains"]
    for k, sample in w.items():
        idx = np.flatnonzero(part != "dense" if k == "pooled" else part == k)
        metrics[k] = report(syn[idx], gates[:, idx], sample, classes, a["strata"][k])
    metrics["wild"] = report(wh, gates[:, 266:], weights(np.random.default_rng(SEED), 400),
                             classes[:2], b, True)
    results["joint"] = all(metrics[k]["point_criterion"] for k in ("pooled", "wild"))
    for k in ("pooled", "wild"):
        print(k, "residual minus geometry", metrics[k]["delta"]["geometry"], flush=True)
    print("joint", results["joint"])
    if verify:
        check(wild.compare(results, read(OUT/"metrics.json")), "R23 verification mismatch")
        print("PASS projection, logit equivalence, prior controls, both target domains")
    else:
        write(OUT/"metrics.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("score", "verify"))
    run(p.parse_args().stage == "verify")
