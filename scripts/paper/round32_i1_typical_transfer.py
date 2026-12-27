"""Class-conditional prototype distances on frozen, cross-domain d18 queries."""
import argparse
from hashlib import sha256
import inspect
from pathlib import Path
import numpy as np

from round30_i1_support import (real, wild, r27, learn, audit, SRC, SEED, DRAWS, RIDGE,
                               read, check, same, digest, write)
from round31_i1_typical import typicality, PRIOR_DF

OUT = real.ROOT/"results/round32/i1_typical_transfer"
DESIGN = "8f02fa07baa372a3183b71fd4c92d2f21e735b0f81767c3d41d1350ada4a8b6a"
FUNCTION = "3507610f1c318ad3bcd9dd1f7a067533aa966a06fe339f643679da077bc69544"
ARMS = ["geometry", "mean_contrast", "geometry_distance", "typical"]


def prototypes(x, contrast, train, tp):
    geom = x[:, :, [0, 2, 3]]
    dist = typicality(geom, contrast, train, tp)
    check(dist.shape == (666, 11, 2) and np.isfinite(dist).all() and dist.min() >= 0
          and not dist[geom[:, :, 0] == 0].any(), "Prototype distances")
    # Verify each training image's result after removing all its prototype contributions.
    for j, i in enumerate(np.flatnonzero(train)):
        sub = train.copy()
        sub[i] = False
        ref = typicality(geom, contrast, sub, np.delete(tp, j, axis=0))
        np.testing.assert_allclose(ref[i], dist[i], rtol=1e-9, atol=1e-8)
    # Non-training images must agree with a prototype built from just 60 training images.
    for i in (0, 180, 266):
        idx = np.r_[np.flatnonzero(train), i]
        check(not train[i], "Reference target")
        ref = typicality(geom[idx], contrast[idx], train[idx], tp)
        np.testing.assert_allclose(ref[-1], dist[i], rtol=1e-9, atol=1e-8)
    return dist


def freeze():
    rows, part, names, area, x, m = real.inputs()
    base, prior, h = real.fit_source([r["key"] for r in rows], area, x, m)
    wr = wild.manifest()
    with np.load(real.OUT/"paired.npz", allow_pickle=False) as f:
        a = r27.evidence(f, m)[0][1]
    with np.load(wild.OUT/"paired.npz", allow_pickle=False) as f:
        wa, wx, wm = wild.features(f, wr)
        b = r27.evidence(f, wm)[0][1]
    idx = [real.ARMS.index(k) for k in ("all", "geometry", "removal")]
    ref = np.concatenate([base[idx], wild.decisions(wa, wx, wm, prior)[idx]], axis=1)
    x, area, contrast = np.concatenate([x, wx]), np.concatenate([area, wa]), np.concatenate([a, b])
    train = np.zeros(len(area), bool)
    train[SRC] = np.asarray(prior["folds"]) < 3
    check(train.sum() == 60 and np.all(part[SRC] == "dense"), "Fit split")
    tp, truth = h.diagonal(axis1=1, axis2=2)[:, :11], h.sum(2)[:, :11]
    hits = tp[train[SRC]]
    dist = prototypes(x, contrast, train, hits)
    designs = (x, np.dstack([x, contrast]), np.dstack([x, dist[:, :, 0]]),
               np.dstack([x, contrast, dist]))
    fitted = dict(prototype_support=(hits >= 16).sum(0).tolist(),
                  source_present=(truth[train[SRC]] > 0).sum(0).tolist())
    gates = []
    for arm, z in zip(ARMS, designs):
        gate, fit = learn(z, area, train[SRC], tp, truth, restrict=False)
        check(fit["presence_rows"] == 660 and fit["recall_rows"] == 522,
              "All-query source fit")
        fitted[arm] = fit
        gates.append(gate)
    gates = np.stack(gates)
    gates.setflags(write=False)
    check(np.array_equal(gates[0], ref[1]) and not gates[:, area < 16].any(), "Gate eligibility")
    same(fitted["geometry"]["parameters"], prior["coefficients"]["geometry"])
    same(fitted["geometry"]["cut"], prior["cuts"]["geometry"])
    fitted.update(gates_shape=list(gates.shape), gates_hex=np.packbits(gates).tobytes().hex())
    return fitted, names, part, gates, wr, wa, prior, ref


def summarize(h, gates, w, names, old):
    n = len(names)
    truth, pixels = h.sum(2)[:, :n], h.sum(1)[:, :n]
    tp = h.diagonal(axis1=1, axis2=2)[:, :n]
    pos = truth > 0
    total, p, q = w@truth, w@pos.sum(1), w@(~pos).sum(1)
    out = dict(images=len(h), classes=names, positives=pos.sum(0).tolist(),
               negatives=(~pos).sum(0).tolist(), no_negative_draws=int((q == 0).sum()),
               metrics={}, by_class={}, delta={}, changes={})
    series, alarms = {}, {}
    for k, gate in zip(ARMS, gates[:, :, :n]):
        hit, fp = tp*gate, (pixels-tp)*gate
        alarm = ~pos & gate & (pixels >= 16)
        a, b = w@hit, w@fp
        iou = wild.ratio(a, total+b)
        recall = hit/truth.clip(1)
        err = w@alarm.sum(1)
        series[k] = dict(alarms=err, negative_fpr=wild.ratio(err, q),
                         positive_recall=wild.ratio(w@recall.sum(1), p),
                         macro_iou=iou.mean(1), tp=a.sum(1), fp=b.sum(1))
        alarms[k] = alarm
        out["metrics"][k] = {key:wild.interval(v) for key, v in series[k].items()}
        out["by_class"][k] = dict(alarms=alarm.sum(0).tolist(), iou=iou[0].tolist(),
            positive_recall=(100*recall.sum(0)/pos.sum(0)).tolist(),
            tp=hit.sum(0).tolist(), fp=fp.sum(0).tolist())
        if k in ARMS[:2]:
            same(out["metrics"][k], old["metrics"][k])
            same(out["by_class"][k], old["by_class"][k])
    for i, j in ((3, 0), (3, 1), (3, 2), (2, 0)):
        first, second = ARMS[i], ARMS[j]
        name = first+"-"+second
        out["delta"][name] = {k:wild.interval(v-series[second][k])
                              for k, v in series[first].items()}
        after, before = gates[i, :, :n], gates[j, :, :n]
        out["changes"][name] = dict(alarm_added=(alarms[first] & ~before).sum(0).tolist(),
                        alarm_removed=(alarms[second] & ~after).sum(0).tolist(),
                        positive_added=(pos & after & ~before).sum(0).tolist(),
                        positive_removed=(pos & before & ~after).sum(0).tolist())
    out["criterion"] = {k:(d["alarms"][0] <= 0 and d["positive_recall"][0] >= 0)
                        for k, d in out["delta"].items()}
    return out


def run(verify):
    check(real.stamp(OUT/"design.json") == DESIGN and read(OUT/"design.json")["arms"] == ARMS
          and sha256(inspect.getsource(typicality).encode()).hexdigest() == FUNCTION
          and (SEED, DRAWS, RIDGE, PRIOR_DF) == (1234, 10000, 4, 4), "Design changed")
    frozen, names, part, gates, wr, wa, prior, reference = freeze()
    old, syn, wh = audit(frozen, np.concatenate([reference[:1], gates]), wr, wa, prior, reference)
    def weights(rng, n):
        return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), DRAWS)])
    rng = np.random.default_rng(SEED)
    w = {"syn":weights(rng, 80), "replica":weights(rng, 86)}
    w["pooled"] = np.hstack((w["syn"], w["replica"]))
    results = dict(design=DESIGN, code=real.stamp(Path(__file__)), seed=SEED, draws=DRAWS,
                   typicality=FUNCTION, prior_df=PRIOR_DF, fitter=wild.script("round30_i1_support"),
                   prior=digest(r27.OUT/"metrics.json"), arms=ARMS, fit=frozen, domains={})
    domains = results["domains"]
    for k, sample in w.items():
        idx = np.flatnonzero(part != "dense" if k == "pooled" else part == k)
        domains[k] = summarize(syn[idx], gates[:, idx], sample, names, old[k])
    domains["wild"] = summarize(wh, gates[:, 266:], weights(np.random.default_rng(SEED), 400),
                                names[:2], old["wild"])
    results["joint"] = {key:all(domains[k]["criterion"][key] for k in ("pooled", "wild"))
                        for key in ("typical-geometry", "typical-mean_contrast")}
    for k in ("pooled", "wild"):
        print(k, "typical minus geometry", domains[k]["delta"]["typical-geometry"])
    print("joint", results["joint"])
    if verify:
        check(wild.compare(results, read(OUT/"metrics.json")), "Changed R32 results")
        print("PASS leave-one-image-out, source-only prototypes, old controls and paired transfer")
    else:
        write(OUT/"metrics.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("score", "verify"))
    run(p.parse_args().stage == "verify")
