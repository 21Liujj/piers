"""Cross-fitted image/class rejection on frozen R9 masks.

Run freeze, score, verify in order. The first pass sees only the training
fold's empirical false alarms in the calibrator. No threshold uses the
held-out panorama or its other profile. R9 already stored every TP/FP/FN,
so rejecting an entire query can be replayed exactly without new inference.
"""
import argparse
import hashlib
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import round9_i1 as r9
from round9_i1 import read, save, sha, PROFILES

OUT = r9.ROOT / "runs/round10/risk"
ARMS = ("projection_base", "projection_limited", "intersection", "support_projection", "repair")
POLICIES = dict(base=(0, "area"), projected=(1, "area"), intersection=(2, "area"),
                support=(3, "area"), repair=(4, "area"), corroborated=(1, "joint"))
PAIRS = [("repair", x) for x in ("projected", "intersection", "support", "base")]
PAIRS += [("corroborated", "projected"), ("corroborated", "repair")]
BUDGETS = (30, 20, 40)
NAMES = tuple(POLICIES)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def folds(ids):
    order = sorted(ids, key=lambda k: hashlib.sha256(("r7/" + k).encode()).hexdigest())
    fold = {key: j % 5 for j, key in enumerate(order)}
    return np.array([fold[k] for k in ids])


def features(src, profile, records, check_r3):
    areas = []
    count = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    for rec in records:
        file = src / profile / (rec["key"] + ".npz")
        check(sha(file) == rec["sha"], "Changed R9 output")
        with np.load(file, allow_pickle=False) as z:
            masks = np.stack([z[k] for k in ARMS])
            text = z["prior"]
        check(masks.shape == (5, 11, 400, 256) and masks.dtype == np.uint8, "R9 geometry")
        check(np.array_equal(masks[1] & text, masks[2]), "Missing agreement mask")
        if check_r3:
            raw = r9.SRC / profile / file.name
            check(sha(raw) == rec["source"], "Changed R3 output")
            with np.load(raw, allow_pickle=False) as z:
                check(np.array_equal(text, z["bounded"]), "Text mask mismatch")
                for i, name in enumerate(("base", "limited")):
                    packed = np.packbits(np.arange(11)[:, None, None] == z[name], axis=2)
                    check(np.array_equal(packed, masks[i]), "Semantic projection mismatch")
        # Entire predicted area, including ignored pixels. No evaluation mask.
        areas.append(count[masks].sum(axis=(2, 3), dtype=np.int64))
    return np.stack(areas)


def reference(src, p, ids):
    path = src / p / "score/per_image.npz"
    meta = read(path.with_name("metrics.json"))
    check(sha(path) == meta["counts"] and sha(src / "frozen.json") == meta["frozen"], "R9 hashes")
    with np.load(path, allow_pickle=False) as z:
        check(z["ids"].tolist() == ids and z["strata"][0] == "all", "R9 image mismatch")
        order = [z["arms"].tolist().index(k) for k in ARMS]
        a = z["tp_fp_fn"][:, order, 0].astype(np.int64)
    check(a.shape == (100, 5, 3, 11) and a.min() >= 0, "R9 count shape")
    y = a[:, :, 0] + a[:, :, 2]
    check(np.all(y == y[:, :1]), "R9 target mismatch")
    return a


def calibrate(train_scores, train_counts, budget):
    t, f, n = train_counts.transpose(1, 0, 2)
    negative = (t+n == 0)
    eligible = negative & (f >= 16)
    limit = int(negative.sum()) * budget // 100
    bad = np.sort(train_scores[eligible])[::-1]
    # Strictly above the first excluded negative. Ties reject together.
    threshold = int(bad[limit]) if len(bad) > limit else -1
    kept = int((bad > threshold).sum())
    check(kept <= limit, "Training budget exceeded")
    return threshold, int(negative.sum()), kept


def decisions(area, counts, fold):
    check(np.all(counts[:, :, 0]+counts[:, :, 1] <= area), "Valid area exceeds inference area")
    gates = np.zeros((len(fold), len(BUDGETS), len(NAMES), 11), dtype=bool)
    calibration = np.zeros((5, len(BUDGETS), len(NAMES), 3), dtype=np.int64)
    for j, (arm, rule) in enumerate(POLICIES.values()):
        rank = area[:, arm]
        if rule == "joint":
            rank = rank * (1 + area[:, 2])
        for k in range(5):
            test = fold == k
            check(test.sum() == 20, "Expected 20 held-out images")
            for b, budget in enumerate(BUDGETS):
                fit = calibrate(rank[~test], counts[~test, arm], budget)
                calibration[k, b, j] = fit
                gates[test, b, j] = rank[test] > fit[0]
    return gates, calibration


def freeze(src, out, check_r3):
    cfg, lock = read(src / "protocol.json"), read(src / "frozen.json")
    ids = cfg["ids"]
    check(len(set(ids)) == len(ids) == 100 and lock["protocol"] == sha(src / "protocol.json")
          and cfg["config"] == r9.CFG and cfg["code"] == sha(Path(r9.__file__)), "R9 protocol")
    fold = folds(ids)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "protocol.json", dict(ids=ids, folds=fold.tolist(), arms=ARMS, policies=POLICIES,
         budgets=BUDGETS, code=sha(Path(__file__)), r9=sha(src / "frozen.json"), checked_r3=check_r3,
         primary="Sparse 30%, repair minus projected, positive query recall. Report realized FPR.",
         secondary="Other methods, 20/40% budgets, additional metrics and matched dense replay.",
         risk="Absent class with >=16 predicted valid pixels. Pooled empirical training cap only.",
         features="Total area A without GT exclusions. Joint ranks by A*(1+intersection area).",
         selection="Keep entire query if rank > training threshold. Ties rejected. No class reweighting.",
         calibration_columns=["threshold", "train_negative_queries", "train_alarms_kept"],
         scope="Supervised historical DensePASS development data, 5-fold image-level OOF."))
    result = {}
    for p in PROFILES:
        records = lock["records"][p]
        check([r["key"] for r in records] == ids, "Profile order")
        area = features(src, p, records, check_r3)
        counts = reference(src, p, ids)
        gates, cal = decisions(area, counts, fold)
        path = out / (p + "_gates.npz")
        np.savez_compressed(path, ids=ids, fold=fold, area=area, keep=gates, calibration=cal)
        result[p] = dict(gates=sha(path), reference=sha(src / p / "score/per_image.npz"))
        print("frozen", p, flush=True)
    save(out / "frozen.json", dict(protocol=sha(out / "protocol.json"), records=result))


def apply_gates(counts, keep):
    actual = counts[:, [a for a, _ in POLICIES.values()]].copy()
    actual[:, :, 2] += actual[:, :, 0] * ~keep
    actual[:, :, :2] *= keep[:, :, None]
    return actual


def summary(counts, keep, w):
    actual = apply_gates(counts, keep)
    dist, arms, delta = {}, {}, {}
    for j, name in enumerate(NAMES):
        d, extra = r9.metrics(actual[:, j], w, True)
        dist[name] = d
        arms[name] = {**{m: float(v[0]) for m, v in d.items()}, **extra}
    for a, b in PAIRS:
        diffs = {}
        for m in ("positive_recall", "positive_iou", "negative_fpr", "mask11", "precision", "recall"):
            v = dist[a][m]-dist[b][m]
            diffs[m] = [float(v[0]), *np.quantile(v[1:], [.025, .975]).tolist()]
        delta[a+"-"+b] = diffs
    return dict(arms=arms, delta=delta)


def score(src, out, verify, check_gt):
    proto, lock = read(out / "protocol.json"), read(out / "frozen.json")
    ids = proto["ids"]
    check(sha(out / "protocol.json") == lock["protocol"] and sha(src / "frozen.json") == proto["r9"]
          and sha(Path(__file__)) == proto["code"] and folds(ids).tolist() == proto["folds"], "Changed R10")
    w = np.vstack([np.ones(100), np.random.default_rng(1234).multinomial(100, np.full(100, .01), 10000)])
    result = dict(frozen=sha(out / "frozen.json"), draws=10000, seed=1234, profiles={},
                  interval="Paired by image, percentile 95%, fixed gates and fitted thresholds, unadjusted.",
                  notes="Positive IoU and recall average present queries. Precision/recall are micro. "
                        "Mask11 pools counts per class first. A held-out FPR above the target is possible.")
    for p in PROFILES:
        path = out / (p + "_gates.npz")
        info = lock["records"][p]
        check(sha(path) == info["gates"] and sha(src / p / "score/per_image.npz") == info["reference"],
              "Gate or counts changed")
        counts = reference(src, p, ids)
        if check_gt:
            from round6_joint_score import ground
            truth = ground(p)
            records = read(src / "frozen.json")["records"][p]
            idx = [r9.ARMS.index(k) for k in ARMS]
            for i, rec in enumerate(records):
                fresh, _ = r9.assess((src, p, rec, truth[rec["key"]]))
                check(np.array_equal(fresh[idx, 0], counts[i]), "R9 labels do not reproduce counts")
        with np.load(path, allow_pickle=False) as z:
            check(z["ids"].tolist() == ids and z["fold"].tolist() == proto["folds"], "Gate order")
            keep = z["keep"]
            if verify:
                pred, cal = decisions(z["area"], counts, z["fold"])
                check(np.array_equal(pred, keep) and np.array_equal(cal, z["calibration"]), "Replay mismatch")
        groups = {str(b): summary(counts, keep[:, j], w) for j, b in enumerate(BUDGETS)}
        groups["ungated"] = summary(counts, np.ones_like(keep[:, 0]), w)
        result["profiles"][p] = groups
        main = groups["30"]
        for k, d in main["arms"].items():
            print(p, k, "FPR, pos recall, pos IoU, mask11",
                  [round(d[m], 4) for m in ("negative_fpr", "positive_recall", "positive_iou", "mask11")])
        print(p, "repair-projected", main["delta"]["repair-projected"], flush=True)
    if verify:
        old = read(out / "metrics.json")
        for p in PROFILES:
            for b, group in result["profiles"][p].items():
                ref = old["profiles"][p][b]
                for section in ("arms", "delta"):
                    check(group[section].keys() == ref[section].keys(), "Missing method")
                    for k, vals in group[section].items():
                        for m, v in vals.items():
                            np.testing.assert_allclose(v, ref[section][k][m], rtol=0, atol=1e-9)
        print("PASS: replayed all R10 decisions and paired intervals.")
    else:
        result["rechecked_gt"] = check_gt
        save(out / "metrics.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score", "verify"])
    parser.add_argument("--source", type=Path, default=r9.OUT)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--check-r3", action="store_true")
    parser.add_argument("--check-gt", action="store_true")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.source, args.out, args.check_r3)
    else:
        score(args.source, args.out, args.stage == "verify", args.check_gt)
