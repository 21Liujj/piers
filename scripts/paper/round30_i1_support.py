"""Source-only fitting on actionable queries, with all-query calibration and evaluation."""
import argparse
from pathlib import Path
import numpy as np

import round27_i1_domain as r27
from round27_i1_domain import (real, wild, check, read, write, digest, same, SEED,
                               DRAWS, RIDGE, calibrate, target_counts)
from round10_presence import fit

OUT = real.ROOT/"results/round30/i1_support"
DESIGN = "b93c4ebaa8fd36cb256bb25aa05e3aeaabd5ba97e9bc15120dedc69635772fe2"
ARMS = ["all", "geometry", "mean_contrast", "supported_geometry", "supported_mean"]
SRC = slice(80, 180)


def coverage(truth, eligible):
    pos = truth > 0
    return dict(positive=pos.sum(0).tolist(), negative=(~pos).sum(0).tolist(),
                eligible_positive=(pos & eligible).sum(0).tolist(),
                eligible_negative=(~pos & eligible).sum(0).tolist())


def learn(x, area, train, tp, truth, restrict):
    eligible = area >= 16
    use = np.broadcast_to(train[:, None], truth.shape)
    if restrict:
        use = use & eligible[SRC]
    clean = x[SRC][use]
    mean, std = clean.mean(0), clean.std(0).clip(.001)
    design = np.concatenate([np.ones((*area.shape, 1)), (x-mean)/std], axis=2)
    pos = truth > 0
    b = fit(design[SRC][use], pos[use].astype(float))
    keep = use & pos
    c = fit(design[SRC][keep], tp[keep]/truth[keep])
    score = (design@b-np.logaddexp(0., -(design@c))).round(7)
    cal = ~train
    cut = calibrate(score[SRC][cal], area[SRC][cal], ~pos[cal], 20, True)
    check(cut[1] == 93 and cut[3] == 9, "Full calibration denominator")
    gate = eligible & (score > cut[0])
    return gate, dict(parameters=np.r_[mean, std, b, c].tolist(), cut=cut,
                      presence_rows=int(use.sum()), recall_rows=int(keep.sum()))


def freeze():
    rows, part, names, area, x, m = real.inputs()
    base, prior, h = real.fit_source([r["key"] for r in rows], area, x, m)
    wr = wild.manifest()
    with np.load(real.OUT/"paired.npz", allow_pickle=False) as data:
        source = r27.evidence(data, m)[0][1]
    with np.load(wild.OUT/"paired.npz", allow_pickle=False) as data:
        wa, wx, wm = wild.features(data, wr)
        target = r27.evidence(data, wm)[0][1]
    idx = [real.ARMS.index(k) for k in ("all", "geometry", "removal")]
    reference = np.concatenate([base[idx], wild.decisions(wa, wx, wm, prior)[idx]], axis=1)
    x, area = np.concatenate([x, wx]), np.concatenate([area, wa])
    joint = np.dstack([x, np.concatenate([source, target])])
    tp, truth = h.diagonal(axis1=1, axis2=2)[:, :11], h.sum(2)[:, :11]
    train = np.asarray(prior["folds"]) < 3
    check(RIDGE == 4 and train.sum() == 60 and len(train) == 100
          and np.all(part[SRC] == "dense") and joint.shape == (666, 11, 18), "Design drift")
    eligible = area >= 16
    summary = {"fit":coverage(truth[train], eligible[SRC][train]),
               "calibration":coverage(truth[~train], eligible[SRC][~train])}
    gates = [np.ones_like(area, bool)]
    for k, design, restrict in zip(ARMS[1:], (x, joint, x, joint), (False, False, True, True)):
        gate, summary[k] = learn(design, area, train, tp, truth, restrict)
        gates.append(gate)
    gates = np.stack(gates)
    gates.setflags(write=False)
    check(np.array_equal(gates[:2], reference[:2]) and not gates[1:, ~eligible].any(),
          "Reference predictions or mask eligibility")
    same(summary["geometry"]["parameters"], prior["coefficients"]["geometry"])
    same(summary["geometry"]["cut"], prior["cuts"]["geometry"])
    summary.update(gates_shape=list(gates.shape), gates_hex=np.packbits(gates).tobytes().hex())
    return summary, names, part, gates, eligible, wr, wa, prior, reference


def audit(summary, gates, wr, wa, prior, reference):
    _, _, h, wh = target_counts(wr, wa, prior, reference)
    old = read(r27.OUT/"metrics.json")
    check(old["code"] == real.stamp(Path(r27.__file__)) and old["design"] == r27.DESIGN
          and old["source19"] == digest(real.OUT/"metrics.json")
          and old["source20"] == digest(wild.OUT/"metrics.json")
          and old["arms"] == r27.ARMS and (old["seed"], old["draws"]) == (SEED, DRAWS),
          "R27 source or protocol changed")
    for field in ("parameters", "cut"):
        same(summary["mean_contrast"][field], old["fit"]["mean_contrast"][field])
    packed = np.frombuffer(bytes.fromhex(old["fit"]["gates_hex"]), dtype=np.uint8)
    shape = old["fit"]["gates_shape"]
    baseline = np.unpackbits(packed, count=int(np.prod(shape))).reshape(shape)
    check(np.array_equal(gates[:3], baseline[[old["arms"].index(k) for k in ARMS[:3]]]),
          "Prior per-query controls")
    return old["domains"], h, wh


def evaluate(h, gates, eligible, w, names, old):
    n = len(names)
    truth, raw = h.sum(2)[:, :n], h.sum(1)[:, :n]
    tp = h.diagonal(axis1=1, axis2=2)[:, :n]
    pos = truth > 0
    gt, p, q = w@truth, w@pos.sum(1), w@(~pos).sum(1)
    out = dict(images=len(h), classes=names, coverage=coverage(truth, eligible[:, :n]),
               no_negative_draws=int((q == 0).sum()), metrics={}, by_class={}, delta={},
               changes={}, factorial={})
    metrics, alarms = {}, {}
    for arm, active in zip(ARMS, gates[:, :, :n]):
        hit, false = active*tp, active*(raw-tp)
        alarm = (~pos) & active & (raw >= 16)
        a, b = w@hit, w@false
        iou = wild.ratio(a, gt+b)
        recalls = hit/truth.clip(1)
        err = w@alarm.sum(1)
        v = dict(alarms=err, negative_fpr=wild.ratio(err, q),
                 positive_recall=wild.ratio(w@recalls.sum(1), p),
                 macro_iou=iou.mean(1), tp=a.sum(1), fp=b.sum(1))
        metrics[arm], alarms[arm] = v, alarm
        out["metrics"][arm] = {k:wild.interval(s) for k, s in v.items()}
        out["by_class"][arm] = dict(alarms=alarm.sum(0).tolist(), iou=iou[0].tolist(),
            positive_recall=(100*recalls.sum(0)/pos.sum(0)).tolist(),
            tp=hit.sum(0).tolist(), fp=false.sum(0).tolist())
        if arm in ARMS[:3]:
            same(out["metrics"][arm], old["metrics"][arm])
            same(out["by_class"][arm], old["by_class"][arm])
    for j, arm in enumerate(ARMS[:-1]):
        out["delta"][arm] = {k:wild.interval(s-metrics[arm][k])
                            for k, s in metrics["supported_mean"].items()}
        before, after = gates[j, :, :n], gates[-1, :, :n]
        out["changes"][arm] = dict(
            alarm_added=(alarms["supported_mean"] & ~before).sum(0).tolist(),
            alarm_removed=(alarms[arm] & ~after).sum(0).tolist(),
            positive_added=(pos & after & ~before).sum(0).tolist(),
            positive_removed=(pos & before & ~after).sum(0).tolist())
    for key in metrics["geometry"]:
        g, m, sg, sm = [metrics[k][key] for k in ARMS[1:]]
        effects = dict(support_geometry=sg-g, support_mean=sm-m, text_full=m-g,
                       text_supported=sm-sg, interaction=(sm-sg)-(m-g),
                       support_avg=.5*((sg-g)+(sm-m)), text_avg=.5*((m-g)+(sm-sg)))
        np.testing.assert_allclose(effects["support_avg"]+effects["text_avg"], sm-g, atol=1e-10)
        out["factorial"][key] = {k:wild.interval(v) for k, v in effects.items()}
    out["criterion"] = {k:(d["alarms"][0] <= 0 and d["positive_recall"][0] >= 0)
                        for k, d in out["delta"].items()}
    return out


def run(verify):
    check(real.stamp(OUT/"design.json") == DESIGN and read(OUT/"design.json")["arms"] == ARMS,
          "Changed R30 protocol")
    frozen, classes, part, gates, eligible, wr, wa, prior, reference = freeze()
    old, syn, wh = audit(frozen, gates, wr, wa, prior, reference)
    def weights(rng, n):
        return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), DRAWS)])
    rng = np.random.default_rng(SEED)
    w = {"syn":weights(rng, 80), "replica":weights(rng, 86)}
    w["pooled"] = np.hstack((w["syn"], w["replica"]))
    results = dict(design=DESIGN, code=real.stamp(Path(__file__)), seed=SEED, draws=DRAWS,
                   prior=digest(r27.OUT/"metrics.json"), arms=ARMS, fit=frozen, domains={})
    domains = results["domains"]
    for k, sample in w.items():
        idx = np.flatnonzero(part != "dense" if k == "pooled" else part == k)
        domains[k] = evaluate(syn[idx], gates[:, idx], eligible[idx], sample, classes, old[k])
    domains["wild"] = evaluate(wh, gates[:, 266:], eligible[266:],
                               weights(np.random.default_rng(SEED), 400), classes[:2], old["wild"])
    results["joint"] = {a:all(domains[k]["criterion"][a] for k in ("pooled", "wild"))
                        for a in ("geometry", "mean_contrast")}
    for k in ("pooled", "wild"):
        print(k, "supported_mean minus geometry", domains[k]["delta"]["geometry"])
    print("joint", results["joint"])
    if verify:
        check(wild.compare(results, read(OUT/"metrics.json")), "Changed R30 results")
        print("PASS source-only eligibility, full calibration, original gates and paired 2x2")
    else:
        write(OUT/"metrics.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score", "verify"))
    run(parser.parse_args().stage == "verify")
