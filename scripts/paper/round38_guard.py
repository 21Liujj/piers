"""Constrain the recipient of R37 text-driven edits using only the original hard map."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

import round37_oof as oof
from round9_verify import interval, weights
from round37_oof import (ARMS, ROOT, assess, compare, digest, prior, read, require, save)

PUBLIC = ROOT / "results/round38/i1_guard"
MASKS = ROOT / "runs/round38/i1_guard"
DESIGN = "59f3c302be67f18806346113668ec9d8b435fbb8f11a7f89a5a517cae1fa1000"
MODEL = PUBLIC / "heads.json"
LOCK = PUBLIC / "predictions.json"
COUNTS = PUBLIC / "paired.npz"
REPORT = PUBLIC / "metrics.json"
MIN_SUPPORT = 16


def guard(raw, proposed):
    """Fallback to the original winner on unsupported transfers; never use label validity."""
    require(raw.shape == (400, 2048) and proposed.shape[-2:] == raw.shape
            and raw.dtype == proposed.dtype == np.uint8 and raw.max() < 13 and proposed.max() < 13,
            "Expected canonical 13-class predictions")
    eligible = np.bincount(raw.ravel(), minlength=13) >= MIN_SUPPORT
    return np.where(eligible[proposed], proposed, raw)


def model():
    require(digest(PUBLIC / "design.json") == DESIGN, "R38 design drift")
    return dict(design=DESIGN, parent=digest(oof.LOCK), heads=digest(oof.MODEL),
                code=digest(Path(__file__)), arms=ARMS, minimum=MIN_SUPPORT)


def apply(job):
    key, expected, reference = job
    with np.load(oof.MASKS / (key + ".npz"), allow_pickle=False) as archive:
        pred = archive["pred"]
    require(sha256(pred.tobytes()).hexdigest() == expected["sha"] and
            sha256(pred[0].tobytes()).hexdigest() == reference, "R37 mask mismatch: " + key)
    guarded = guard(pred[0], pred)
    populations = np.stack([np.bincount(mask.ravel(), minlength=13) for mask in guarded])
    low = populations[0] < MIN_SUPPORT
    require(np.all(populations[:, low] <= populations[0, low]) and np.array_equal(guarded[0], pred[0]),
            "New low-support pixels")
    with (MASKS / (key + ".npz")).open("xb") as stream:
        np.savez_compressed(stream, pred=guarded)
    return dict(head=expected["head"], sha=sha256(guarded.tobytes()).hexdigest(),
                vetoed=(guarded != pred).sum((1, 2)).tolist())


def freeze(items, ids, head, workers):
    spec = model()
    old = read(oof.LOCK)
    require(old["model"] == spec["heads"] and not MODEL.exists() and not LOCK.exists(), "Existing or stale lock")
    tasks = [(key, old["records"][key], item[1][0]) for key, item in zip(ids, items, strict=True)]
    MASKS.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers) as pool:
        records = dict(zip(ids.tolist(), pool.map(apply, tasks), strict=True))
    require(all(records[key]["head"] == index for key, index in zip(ids, head)), "Wrong source head")
    save(MODEL, spec)
    save(LOCK, dict(model=digest(MODEL), records=records))
    print("PASS constrained writeback", len(records), "images, vetoed by arm",
          np.sum([rec["vetoed"] for rec in records.values()], 0).tolist())


def compare_guard(before, after, areas):
    draws = weights(len(before))
    truth = before[:, 0].sum(2)
    eligible = truth[:, :11] > 0
    positive = draws @ eligible.sum(1)
    def outcomes(matrix):
        hits = matrix.diagonal(axis1=1, axis2=2)
        counts = matrix.sum(1)
        iou = 100 * (draws @ hits) / (draws @ (truth + counts - hits)).clip(1)
        recall = (hits[:, :11] / truth[:, :11].clip(1)).sum(1)
        alarm = (~eligible) & (counts[:, :11] >= 16)
        return dict(miou=iou.mean(1), recall=100 * (draws @ recall) / positive,
                    alarms=draws @ alarm.sum(1), correct=draws @ hits.sum(1),
                    false_pixels=draws @ (counts[:, :11] - hits[:, :11]).sum(1))
    raw = outcomes(before[:, 0])
    unconstrained = outcomes(before[:, 1])
    guarded = outcomes(after[:, 1])
    return dict(low_support_positive=int(((areas[:, :11] < MIN_SUPPORT) & eligible).sum()),
        versus_r37={key: interval(value - unconstrained[key]) for key, value in guarded.items()},
        versus_raw={key: interval(value - raw[key]) for key, value in guarded.items()})


def screens(results):
    differences = results["joint_minus"]
    controls = ["raw", "half_turn", "shift_median"]
    recall = all(differences[name]["recall"][1] > 0 for name in controls)
    precision = all(differences[name]["miou"][1] > 0 for name in controls)
    return dict(constrained_recall=bool(recall and results["arms"]["joint"]["newly_alarmed"] == 0
                                      and differences["raw"]["miou"][0] >= 0), superior_miou=precision)


def run(stage, workers):
    items, _, meta, _, ids, head = oof.inputs()
    if stage == "freeze":
        freeze(items, ids, head, workers)
        return
    require(compare(model(), read(MODEL)), "Guard changed")
    hist, changes, area = oof.ledger(stage == "score", items, meta, ids, head, workers, PUBLIC, MASKS)
    require(read(oof.REPORT)["counts"] == digest(oof.COUNTS), "R37 ledger changed")
    with np.load(oof.COUNTS, allow_pickle=False) as previous:
        old = previous["hist"]
        vetoed = np.asarray([row["vetoed"] for row in read(LOCK)["records"].values()])
        require(list(read(LOCK)["records"]) == ids.tolist() and np.array_equal(previous["ids"], ids)
                and np.array_equal(old[:, 0], hist[:, 0]) and np.array_equal(previous["area"], area)
                and np.array_equal(previous["changes"][:, :, 0] - changes[:, :, 0], vetoed), "Mismatched vetoes")
    groups = {}
    for part in ("dense", "syn", "replica"):
        use = np.asarray(meta["part"]) == part
        stats = assess(ids[use], hist[use], changes[use], area[use])
        stats.update(compare_guard(old[use], hist[use], area[use]), vetoed=int(vetoed[use, 1].sum()))
        groups[part] = stats
        joint = stats["arms"]["joint"]
        print(part, "vetoed", stats["vetoed"], "net", joint["net"][0], "new/withdrawn alarms",
              joint["newly_alarmed"], joint["withdrawn"], "mIoU", joint["miou"][0], "recall", joint["recall"][0])
        print("vs raw", stats["versus_raw"], "vs R37", stats["versus_r37"])
        print("vs controls", {name: {key: np.round(entry[key], 5).tolist() for key in ("recall", "miou")}
                               for name, entry in stats["joint_minus"].items()})
    result = dict(groups=groups, folds=oof.points(hist, head), screens=screens(groups["dense"]),
                  counts=digest(COUNTS), parent=digest(oof.REPORT), draws=10000, seed=1234)
    if stage == "score":
        save(REPORT, result)
    else:
        require(compare(result, read(REPORT)), "R38 score changed")
    print("PASS", stage, result["screens"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score", "verify"])
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.stage, args.workers)