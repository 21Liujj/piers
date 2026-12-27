"""Freeze one mean-competitor gate and one own-prompt control on source data."""
import argparse
from pathlib import Path
import numpy as np

from round23_i1_residual import (real, wild, target_counts, DRAWS, SEED, RIDGE, predict,
                                 calibrate, check, read, digest, same, write)

OUT = real.ROOT/"results/round27/i1_domain"
DESIGN = "14a79331785abcd0e2259187763b79bfa3e1d6cad8a65d8002b0b77e34fa7415"
ARMS = ["all", "geometry", "removal", "own", "mean_contrast"]


def evidence(z, previous):
    sim = z["sim"][:, :, :2, :].astype(np.float64)
    support = z["n"] > 0
    delta = sim[:, :, 0]-sim[:, :, 1]
    own = delta.diagonal(axis1=1, axis2=2).copy()
    contrast = own-(delta.sum(2)-own)/10
    # A common perturbation to all 11 cosines cancels in the centered form.
    np.testing.assert_allclose(contrast, (own-delta.mean(2))*1.1, atol=1e-14, rtol=0)
    c = np.arange(11)
    target = sim[:, c, :, c].transpose(1, 0, 2)
    sim[:, c, :, c] = -np.inf
    old = target-sim.max(3)
    old[~support] = 0
    same(old, previous[:, :, :2])
    rival = sim.argmax(3)
    own[~support] = contrast[~support] = 0.
    return np.stack([own, contrast]), support, support & (rival[:, :, 0] != rival[:, :, 1])


def freeze():
    rows, part, names, area, x, m = real.inputs()
    base, prior, h = real.fit_source([r["key"] for r in rows], area, x, m)
    wr = wild.manifest()
    with np.load(real.OUT/"paired.npz", allow_pickle=False) as z:
        a = evidence(z, m)
    with np.load(wild.OUT/"paired.npz", allow_pickle=False) as z:
        wa, wx, wm = wild.features(z, wr)
        b = evidence(z, wm)
    old_wild = wild.decisions(wa, wx, wm, prior)
    idx = [real.ARMS.index(k) for k in ARMS[:3]]
    old = np.concatenate([base[idx], old_wild[idx]], axis=1)
    features = np.concatenate([a[0], b[0]], axis=1)
    support, switched = [np.concatenate([a[j], b[j]]) for j in (1, 2)]
    x, area = np.concatenate([x, wx]), np.concatenate([area, wa])
    src = slice(80, 180)
    train = np.zeros(len(area), bool)
    train[src] = np.asarray(prior["folds"]) < 3
    cal = ~train[src]
    check(train.sum() == 60 and cal.sum() == 40 and np.all(part[src] == "dense")
          and len(area) == 666 and RIDGE == 4 and np.array_equal(support, area > 0),
          "Source split, support or regularizer")
    tp, truth, px = h.diagonal(axis1=1, axis2=2), h.sum(2), h.sum(1)
    counts = np.stack([tp, px-tp, truth-tp], 1)[:, :, :11]
    fitted, new = {}, []
    for arm, feature in zip(ARMS[3:], features):
        _, value, _, beta = predict(np.dstack([x, feature]), train, counts[~cal])
        score = value.round(7)
        cut = calibrate(score[src][cal], area[src][cal], truth[cal, :11] == 0, 20, True)
        check(cut[1] == 93 and cut[3] == 9, "Calibration support")
        new.append((area >= 16) & (score > cut[0]))
        fitted[arm] = dict(parameters=beta.tolist(), cut=cut)
    gates = np.concatenate([old, np.stack(new)])
    gates.setflags(write=False)
    fitted.update(gates_shape=list(gates.shape), gates_hex=np.packbits(gates).tobytes().hex())
    return fitted, names, part, gates, wr, wa, prior, support, switched


def summarize(h, gates, weights, names, reference, support, switched, is_wild=False):
    # Same estimands as R23, evaluated jointly to retain candidate-control pairing.
    n = len(names)
    truth, pix = h.sum(2)[:, :n], h.sum(1)[:, :n]
    tp = h.diagonal(axis1=1, axis2=2)[:, :n]
    pos = truth > 0
    gt = weights@truth
    p, q = weights@pos.sum(1), weights@(~pos).sum(1)
    out = dict(images=len(h), classes=names, positives=pos.sum(0).tolist(),
               negatives=(~pos).sum(0).tolist(), no_negative_draws=int((q == 0).sum()),
               nonempty=int(support[:, :n].sum()), switched=int(switched[:, :n].sum()),
               metrics={}, by_class={}, delta={}, changes={})
    series, alarms = {}, {}
    for k, gate in zip(ARMS, gates[:, :, :n]):
        hit, fp = tp*gate, (pix-tp)*gate
        alarm = ~pos & gate & (pix >= 16)
        a, b = weights@hit, weights@fp
        iou = wild.ratio(a, gt+b)
        recall = hit/truth.clip(1)
        err = weights@alarm.sum(1)
        series[k] = dict(alarms=err, negative_fpr=wild.ratio(err, q),
                         positive_recall=wild.ratio(weights@recall.sum(1), p),
                         macro_iou=iou.mean(1), tp=a.sum(1), fp=b.sum(1))
        alarms[k] = alarm
        out["metrics"][k] = {field:wild.interval(v) for field, v in series[k].items()}
        out["by_class"][k] = dict(alarms=alarm.sum(0).tolist(), iou=iou[0].tolist(),
            positive_recall=(100*recall.sum(0)/pos.sum(0)).tolist(),
            tp=hit.sum(0).tolist(), fp=fp.sum(0).tolist())
        if k in ARMS[:3]:
            ref = reference["arms"][k] if is_wild else reference["arms"][k]["metrics"]
            for field, value in out["metrics"][k].items():
                same(value, ref["mask11" if not is_wild and field == "macro_iou" else field])
    for j, k in enumerate(ARMS[:-1]):
        out["delta"][k] = {field:wild.interval(v-series[k][field])
                          for field, v in series["mean_contrast"].items()}
        before, after = gates[j, :, :n], gates[-1, :, :n]
        add, remove = after & ~before, before & ~after
        out["changes"][k] = dict(
            alarm_added=(alarms["mean_contrast"] & add).sum(0).tolist(),
            alarm_removed=(alarms[k] & remove).sum(0).tolist(),
            positive_added=(add & pos).sum(0).tolist(),
            positive_removed=(remove & pos).sum(0).tolist(),
            changed_with_switch=int(((before != after) & switched[:, :n]).sum()),
            changed=int((before != after).sum()))
    d = out["delta"]["geometry"]
    out["point_criterion"] = bool(d["alarms"][0] <= 0 and d["positive_recall"][0] >= 0)
    return out


def run(verify):
    check(real.stamp(OUT/"design.json") == DESIGN and read(OUT/"design.json")["arms"] == ARMS
          and SEED == 1234 and DRAWS == 10000, "Changed design")
    fitted, classes, part, gates, wr, wa, prior, support, switched = freeze()
    # R23 rechecks both historical ledgers and reference gates before scoring targets.
    a, b, syn, wh = target_counts(wr, wa, prior, gates)
    def draws(rng, n):
        return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), DRAWS)])
    rng = np.random.default_rng(SEED)
    w = {"syn":draws(rng, 80), "replica":draws(rng, 86)}
    w["pooled"] = np.hstack((w["syn"], w["replica"]))
    results = dict(design=DESIGN, code=real.stamp(Path(__file__)), arms=ARMS,
                   seed=SEED, draws=DRAWS, source19=digest(real.OUT/"metrics.json"),
                   source20=digest(wild.OUT/"metrics.json"), helper=wild.script("round23_i1_residual"),
                   fit=fitted, domains={})
    metrics = results["domains"]
    for k, weights in w.items():
        idx = np.flatnonzero(part != "dense" if k == "pooled" else part == k)
        metrics[k] = summarize(syn[idx], gates[:, idx], weights, classes, a["strata"][k],
                               support[idx], switched[idx])
    metrics["wild"] = summarize(wh, gates[:, 266:], draws(np.random.default_rng(SEED), 400),
                                classes[:2], b, support[266:], switched[266:], True)
    results["joint"] = all(metrics[k]["point_criterion"] for k in ("pooled", "wild"))
    for k in ("pooled", "wild"):
        print(k, "mean_contrast minus geometry", metrics[k]["delta"]["geometry"], flush=True)
    print("joint", results["joint"])
    if verify:
        check(wild.compare(results, read(OUT/"metrics.json")), "R27 verification mismatch")
        print("PASS view contrasts, source-only fit, frozen decisions and paired transfers")
    else:
        write(OUT/"metrics.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("score", "verify"))
    run(p.parse_args().stage == "verify")
