"""Native scoring and single-image deletion diagnostics for R36."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from round9_verify import interval, weights
from round16_labels import verify as verify_reference
from round36_residual import (ARMS, LOCK, MASKS, MODEL, PUBLIC, SHIFTS, compare, digest,
                              fit, prior, read, require, save)

COUNTS = PUBLIC / "paired.npz"
REPORT = PUBLIC / "metrics.json"


def collect(task):
    item, expected = task
    with np.load(MASKS / (item[0] + ".npz"), allow_pickle=False) as archive:
        masks = archive["pred"]
    require(sha256(masks.tobytes()).hexdigest() == expected and masks.dtype == np.uint8
            and masks.shape == (len(ARMS), 400, 2048) and masks.max() < 13
            and sha256(masks[0].tobytes()).hexdigest() == item[1][0], "Frozen prediction mismatch")
    gt = prior.truth(item)
    region = gt < 13
    truth = gt[region].astype(np.int32)
    rows = np.arange(len(gt)) * 400 // len(gt)
    before = masks[0, rows][region]
    hist, changes = [], []
    for mask in masks:
        after = mask[rows][region]
        changed = before != after
        hist.append(np.bincount(truth * 13 + after, minlength=169).reshape(13, 13))
        changes.append([(masks[0] != mask).sum(), changed.sum(),
                        (changed & (after == truth)).sum(), (changed & (before == truth)).sum()])
    return np.stack(hist), np.asarray(changes), np.bincount(masks[0].ravel(), minlength=13)


def ledger(create, workers):
    train, items, scores, meta, _ = prior.inputs()
    frozen = read(LOCK)
    ids = np.asarray(meta["ids"])
    require(compare(fit(train, scores, ids), read(MODEL)) and frozen["model"] == digest(MODEL)
            and set(frozen["records"]) == set(ids[~train]), "Different source fit or cohort")
    if create:
        require(not COUNTS.exists() and not REPORT.exists(), "Existing R36 results")
        tasks = [(items[index], frozen["records"][ids[index]]) for index in np.flatnonzero(~train)]
        with ProcessPoolExecutor(workers) as pool:
            hist, changes, area = (np.stack(values) for values in zip(*pool.map(collect, tasks)))
        with COUNTS.open("xb") as stream:
            np.savez_compressed(stream, ids=ids[~train], hist=hist, changes=changes, area=area,
                                arms=ARMS, lock=digest(LOCK))
    with np.load(COUNTS, allow_pickle=False) as archive:
        require(archive["lock"].item() == digest(LOCK) and archive["arms"].tolist() == ARMS
                and np.array_equal(archive["ids"], ids[~train]), "Changed count ledger")
        hist, changes, area = archive["hist"], archive["changes"], archive["area"]
    with np.load(prior.REFERENCE / "paired.npz", allow_pickle=False) as archive:
        original = dict(archive)
    verify_reference(original, meta)
    correct = hist.trace(axis1=2, axis2=3)
    require(np.array_equal(hist[:, 0], original["hist"][~train, 0]) and hist.min() >= 0
            and np.all(hist.sum(3) == hist[:, :1].sum(3)) and np.all(area.sum(1) == 400 * 2048)
            and changes.min() >= 0 and np.all(changes[:, :, 2:].sum(2) <= changes[:, :, 1])
            and np.array_equal(correct - correct[:, :1], changes[:, :, 2] - changes[:, :, 3]),
            "Different reference, support or pixel changes")
    return np.asarray(meta["part"])[~train], ids[~train], hist, changes, area


def leave_one(hist):
    others = hist.sum(0) - hist
    tp = others.diagonal(axis1=-2, axis2=-1)
    return (100 * tp / (others.sum(-1) + others.sum(-2) - tp).clip(1)).mean(-1)


def assess(ids, hist, changes, area):
    draws = weights(len(ids))
    truth = hist[:, 0].sum(2)
    positive = truth[:, :11] > 0
    missing = positive & (area[:, :11] == 0)
    raw_alarm = (~positive) & (hist[:, 0].sum(1)[:, :11] >= 16)
    total = draws @ truth.sum(1)
    npos = draws @ positive.sum(1)
    details, series = {}, {}
    for index, name in enumerate(ARMS):
        matrix = hist[:, index]
        tp = matrix.diagonal(axis1=1, axis2=2)
        prediction = matrix.sum(1)
        iou = 100 * (draws @ tp) / (draws @ (truth + prediction - tp)).clip(1)
        alarm = (~positive) & (prediction[:, :11] >= 16)
        recovered = missing & (tp[:, :11] > 0)
        recall = (tp[:, :11] / truth[:, :11].clip(1)).sum(1)
        series[name] = dict(miou=iou.mean(1), accuracy=100 * (draws @ tp.sum(1)) / total,
            recall=100 * (draws @ recall) / npos, alarms=draws @ alarm.sum(1),
            recovered=draws @ recovered.sum(1), net=draws @ (changes[:, index, 2] - changes[:, index, 3]))
        raw, valid, won, harmed = changes[:, index].sum(0).tolist()
        details[name] = dict(raw=raw, valid=valid, won=won, harmed=harmed, iou=iou[0].tolist(),
            newly_alarmed=int((alarm & ~raw_alarm).sum()), withdrawn=int((raw_alarm & ~alarm).sum()),
            recovered_by_class=recovered.sum(0).tolist(), alarms_by_class=alarm.sum(0).tolist())
    series["shift_median"] = {field: np.median([series[name][field] for name in SHIFTS], axis=0)
                              for field in series["joint"]}
    details["shift_median"] = {}
    for name, metrics in series.items():
        details[name].update({field: interval(values) for field, values in metrics.items()})
    differences = {name: {field: interval(values - series[name][field])
                          for field, values in series["joint"].items()}
                   for name in ("raw", "half_turn", "shift_median", "top2")}
    loo = leave_one(hist[:, 1]) - leave_one(hist[:, 0])
    return dict(images=len(ids), positive=int(positive.sum()), negative=int((~positive).sum()),
                unpredicted=int(missing.sum()), arms=details, joint_minus=differences,
                leave_one=dict(zip(ids.tolist(), loo.tolist())),
                top2_minus_raw=interval(series["top2"]["miou"] - series["raw"]["miou"]))


def run(stage, workers):
    parts, ids, hist, changes, area = ledger(stage == "score", workers)
    groups = {}
    for part in ("dense", "syn", "replica"):
        subset = parts == part
        results = assess(ids[subset], hist[subset], changes[subset], area[subset])
        groups[part] = results
        for name in ("raw", "joint", "top2", "half_turn", "shift_median"):
            arm = results["arms"][name]
            print(part, name, {key: round(arm[key][0], 5) for key in ("miou", "accuracy", "recall", "alarms", "recovered", "net")})
        print("joint minus", {name: np.round(entry["miou"], 6).tolist() for name, entry in results["joint_minus"].items()})
        loo = results["leave_one"].values()
        print("leave-one range", min(loo), max(loo))
    primary = groups["dense"]["joint_minus"]
    passed = all(primary[ref]["miou"][1] > 0 for ref in ("raw", "half_turn", "shift_median"))
    result = dict(groups=groups, screen=passed, counts=digest(COUNTS), reference=digest(prior.REFERENCE / "paired.npz"),
                  code=digest(Path(__file__)), seed=1234, draws=10000)
    if stage == "score":
        save(REPORT, result)
    else:
        require(compare(result, read(REPORT)), "R36 replay mismatch")
    print("PASS", stage, "joint screen", passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["score", "verify"])
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.stage, args.workers)