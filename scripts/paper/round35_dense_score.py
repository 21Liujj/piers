"""Native 13-class segmentation, text increment and risk on frozen evaluation masks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

import round35_calibration as calibration
from round9_verify import interval, weights
from round16_labels import verify as verify_reference
from round20_i1_wild import compare
from round35_calibration import ARMS, MASKS, MODEL, PRED, PUBLIC, REFERENCE, digest, read, require, save, truth

COUNTS = PUBLIC / "paired.npz"
REPORT = PUBLIC / "metrics.json"
CONTROLS = ["raw", "semantic", "shift_median", "bias", "half_turn"]


def collect(task):
    item, expected = task
    key = item[0]
    with np.load(MASKS / (key + ".npz"), allow_pickle=False) as archive:
        pred = archive["pred"]
    require(pred.shape == (len(ARMS), 400, 2048) and pred.dtype == np.uint8 and pred.max() < 13
            and sha256(pred.tobytes()).hexdigest() == expected
            and sha256(pred[0].tobytes()).hexdigest() == item[1][0], "Wrong frozen masks: " + key)
    gt = truth(item)
    rows = np.arange(len(gt)) * 400 // len(gt)
    valid = gt != 255
    actual = gt[valid].astype(np.int32)
    refs = [ARMS.index(name) for name in ("raw", "semantic")]
    original = [pred[index, rows][valid] for index in refs]
    hist, transitions, area = [], [], []
    for mask in pred:
        after = mask[rows][valid]
        hist.append(np.bincount(13 * actual + after, minlength=169).reshape(13, 13))
        area.append(np.bincount(mask.ravel(), minlength=13))
        records = []
        for index, before in zip(refs, original):
            changed = before != after
            records.append([np.count_nonzero(mask != pred[index]), int(changed.sum()),
                            int((changed & (after == actual)).sum()), int((changed & (before == actual)).sum())])
        transitions.append(records)
    return np.stack(hist), np.asarray(transitions), np.stack(area)


def ledger(create, workers):
    train, items, _, meta, _ = calibration.inputs()
    frozen = read(PRED)
    model = read(MODEL)
    ids = np.asarray(meta["ids"])[~train]
    require(frozen["model"] == digest(MODEL) and model["code"] == digest(Path(calibration.__file__))
            and set(frozen["records"]) == set(ids) and model["arms"] == ARMS, "Unverified model")
    if create:
        require(not COUNTS.exists() and not REPORT.exists(), "Existing R35 score")
        tasks = [(items[index], frozen["records"][items[index][0]]) for index in np.flatnonzero(~train)]
        with ProcessPoolExecutor(workers) as pool:
            hist, transitions, area = (np.stack(block) for block in zip(*pool.map(collect, tasks)))
        with COUNTS.open("xb") as stream:
            np.savez_compressed(stream, ids=ids, arms=ARMS, hist=hist, transitions=transitions, area=area,
                                predictions=digest(PRED))
    with np.load(COUNTS, allow_pickle=False) as archive:
        require(archive["predictions"].item() == digest(PRED) and archive["arms"].tolist() == ARMS
                and np.array_equal(archive["ids"], ids), "Changed scoring order")
        hist, transitions, area = archive["hist"], archive["transitions"], archive["area"]
    with np.load(REFERENCE / "paired.npz", allow_pickle=False) as archive:
        expected = dict(archive)
    verify_reference(expected, meta)
    require(hist.shape == (len(ids), len(ARMS), 13, 13) and hist.min() >= 0
            and np.array_equal(hist[:, 0], expected["hist"][~train, 0])
            and np.all(hist.sum(3) == hist[:, :1].sum(3)) and np.all(area.sum(2) == 400 * 2048),
            "Native baseline or denominator mismatch")
    raw, valid, won, lost = transitions.transpose(3, 0, 1, 2)
    correct = hist.trace(axis1=2, axis2=3)
    require(transitions.min() >= 0 and np.all(won + lost <= valid)
            and np.array_equal(won - lost, correct[:, :, None] - correct[:, None, [0, 2]])
            and np.all(raw <= 400 * 2048), "Incorrect change ledger")
    for name, scale in model["scales"].items():
        if scale == 0:
            require(not raw[:, ARMS.index(name), 1].any(), "Zero residual changed class")
    return np.asarray(meta["part"])[~train], hist, transitions, area


def assess(hist, transitions, area):
    draws = weights(len(hist))
    truth = hist[:, 0].sum(2)
    positive = truth[:, :11] > 0
    absent = ~positive
    unseen = positive & (area[:, 0, :11] == 0)
    totals = draws @ truth.sum(1)
    positives = draws @ positive.sum(1)
    details, series = {}, {}
    for index, name in enumerate(ARMS):
        matrix = hist[:, index]
        tp = matrix.diagonal(axis1=1, axis2=2)
        prediction = matrix.sum(1)
        iou = 100 * (draws @ tp) / (draws @ (truth + prediction - tp)).clip(1)
        alarms = absent & (prediction[:, :11] >= 16)
        recall = (tp[:, :11] / truth[:, :11].clip(1)).sum(1)
        recovered = unseen & (tp[:, :11] > 0)
        series[name] = dict(miou=iou.mean(1), accuracy=100 * (draws @ tp.sum(1)) / totals,
                            correct=draws @ tp.sum(1), recall=100 * (draws @ recall) / positives,
                            alarms=draws @ alarms.sum(1), recovered=draws @ recovered.sum(1))
        edits = {}
        for ref, block in zip(("raw", "semantic"), transitions[:, index].transpose(1, 0, 2)):
            raw, valid, won, lost = block.sum(0).tolist()
            edits[ref] = dict(raw=raw, valid=valid, won=won, harmed=lost, net=won-lost)
        details[name] = dict(iou=iou[0].tolist(), alarms_by_class=alarms.sum(0).tolist(),
                             recoveries=recovered.sum(0).tolist(), edits=edits)
    series["shift_median"] = {field: np.median([series[name][field] for name in ARMS[5:]], axis=0)
                              for field in series["joint"]}
    details["shift_median"] = {}
    for name, metrics in series.items():
        details[name].update({field: interval(vector) for field, vector in metrics.items()})
    pairs = [("joint", ref) for ref in CONTROLS] + [("semantic", "raw"), ("bias", "raw")]
    delta = {left + "-" + right: {field: interval(values - series[right][field])
              for field, values in series[left].items()} for left, right in pairs}
    return dict(images=len(hist), valid=int(truth.sum()), positive=int(positive.sum()), negative=int(absent.sum()),
                unpredicted=int(unseen.sum()), arms=details, delta=delta)


def run(stage, workers):
    parts, hist, changes, areas = ledger(stage == "score", workers)
    groups = {}
    for part in ("dense", "syn", "replica"):
        selection = parts == part
        results = assess(hist[selection], changes[selection], areas[selection])
        groups[part] = results
        for name in [*ARMS[:5], "shift_median"]:
            arm = results["arms"][name]
            print(part, name, {field: round(arm[field][0], 5)
                  for field in ("miou", "accuracy", "recall", "alarms", "recovered")})
        print("joint edits", results["arms"]["joint"]["edits"])
        print("paired mIoU pp", {pair: np.round(entry["miou"], 5).tolist() for pair, entry in results["delta"].items()})
    primary = groups["dense"]["delta"]
    passed = all(primary["joint-" + ref]["miou"][1] > 0 for ref in CONTROLS[:3])
    result = dict(groups=groups, screen=passed, seed=1234, draws=10000, counts=digest(COUNTS),
                  reference=digest(REFERENCE / "paired.npz"), code=digest(Path(__file__)))
    if stage == "score":
        save(REPORT, result)
    else:
        require(compare(result, read(REPORT)), "R35 results changed")
    print("PASS", stage, "joint screen", passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["score", "verify"])
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.stage, args.workers)