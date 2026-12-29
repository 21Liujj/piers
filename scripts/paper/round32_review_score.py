"""Score R32 one-call blind-spot nominations and native-resolution mask additions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from round9_verify import interval, weights
from round16_labels import jobs, verify as verify_reference
from round20_i1_wild import compare
from round29_proposals import REFERENCE, original
from round32_review import ARMS, PLAN, PUBLIC, ROOT, digest, prev, proposals, read, require, save

COUNTS = PUBLIC / "paired.npz"
REPORT = PUBLIC / "metrics.json"
CONTROLS = ["semantic", "half_turn", "shift_median", "rgb"]


def collect(task):
    item, cells, classes, views, expected = task
    key, hashes, _, path, label_sha, height, mapping = item
    pred = original(key, hashes[0])
    source = path.read_bytes()
    require(sha256(source).hexdigest() == label_sha, "Changed native labels")
    with Image.open(BytesIO(source)) as image:
        labels = np.asarray(image)
    require(labels.shape == (height, 2048) and labels.min() >= 0
            and np.all((labels < len(mapping)) | (labels == 255)), "Invalid labels")
    lut = np.full(256, 255, np.uint8)
    lut[:len(mapping)] = mapping
    truth = lut[labels]
    rows = np.arange(height) * 400 // height
    deltas, changes = [], []
    for cell, channel, view in zip(cells, classes, views, strict=True):
        band, column = divmod(int(cell), 32)
        cols = slice(64 * column, 64 * (column + 1))
        inside = rows // 80 == band
        gt = truth[inside, cols]
        before = pred[rows[inside], cols]
        require(not np.any(before == channel) and int((gt == channel).sum()) == expected[band, column, channel],
                "Nonempty cell or changed GT projection")
        add = (view == channel)[rows[inside] % 80] & (gt != 255)
        code = 13 * gt[add].astype(int)
        old = np.bincount(code + before[add], minlength=169).reshape(13, 13)
        new = np.bincount(code + channel, minlength=169).reshape(13, 13)
        deltas.append(new - old)
        changes.append([int((view == channel).sum()), int(add.sum()), int(new.trace()), int(old.trace())])
    return np.stack(deltas), np.asarray(changes)


def inputs(create, workers):
    plan = proposals()
    lock = read(PUBLIC / "frozen.json")
    require(read(PLAN) == plan and lock["plan"] == digest(PLAN)
            and lock["views"] == digest(PUBLIC / "views.npz"), "Different review lock")
    cells = np.asarray(plan["cells"]).T
    classes = np.asarray(plan["classes"]).T
    items, meta = jobs(REFERENCE, ROOT.parent / "data")
    with np.load(REFERENCE / "paired.npz", allow_pickle=False) as archive:
        ref = dict(archive)
    verify_reference(ref, meta)
    with np.load(prev.FEATURES, allow_pickle=False) as source:
        test = ~source["train"]
        area = source["area"][test]
        require(np.array_equal(source["ids"], ref["ids"]) and ref["ids"][test].tolist() == plan["ids"],
                "Changed test images")
    path = prev.GRID / "cells.npz"
    require(digest(path) == read(prev.REPORT)["evaluation"], "R31 evaluation drift")
    with np.load(path, allow_pickle=False) as archive:
        require(archive["ids"].tolist() == plan["ids"], "Wrong R28 order")
        missing = archive["missed"]
    eligible = prev.eligible_cells(area)
    index = np.arange(len(cells))[:, None]
    address = (index, cells // 32, cells % 32, classes)
    require(eligible[address].all(), "Ineligible nomination")
    threshold = np.where(ref["part"][test] == "dense", 16, 41)
    hits = missing[address] >= threshold[:, None]
    possible = eligible & (missing >= threshold[:, None, None, None])
    uniform = possible.sum((1, 2, 3)) / eligible.sum((1, 2, 3))
    if create:
        require(not COUNTS.exists() and not REPORT.exists(), "Existing R32 output")
        with np.load(PUBLIC / "views.npz", allow_pickle=False) as views:
            unique = [np.unique(row) for row in cells]
            labels = views["labels"]
            require(views["ids"].tolist() == plan["ids"] and np.array_equal(np.concatenate(unique), views["cells"])
                    and labels.shape == (lock["calls"], 80, 64) and labels.max() < 13, "Wrong verifier views")
        tasks = []
        offset = 0
        for position, original_id in enumerate(np.flatnonzero(test)):
            chosen = labels[offset + np.searchsorted(unique[position], cells[position])]
            tasks.append((items[original_id], cells[position], classes[position], chosen, missing[position]))
            offset += len(unique[position])
        with ProcessPoolExecutor(workers) as pool:
            delta, changes = (np.stack(values) for values in zip(*pool.map(collect, tasks)))
        with COUNTS.open("xb") as stream:
            np.savez_compressed(stream, ids=plan["ids"], delta=delta, changes=changes)
    with np.load(COUNTS, allow_pickle=False) as archive:
        require(archive["ids"].tolist() == plan["ids"], "R32 archive order")
        delta, changes = archive["delta"], archive["changes"]
    base = ref["hist"][test, 0]
    raw, valid, won, harmed = changes.transpose(2, 0, 1)
    require(delta.shape == (206, len(ARMS), 13, 13) and np.all(delta.sum(3) == 0)
            and np.all((base[:, None] + delta) >= 0) and np.all(changes >= 0)
            and np.all(won + harmed <= valid) and np.all(won <= missing[address])
            and np.array_equal(delta.trace(axis1=2, axis2=3), won - harmed), "Invalid writeback counts")
    no_prediction = area.sum((1, 2)) == 0
    return ref["part"][test], base, delta, changes, classes, hits, uniform, no_prediction


def assess(base, delta, changes, classes, hits, uniform, empty):
    draws = weights(len(base))
    truth = base.sum(2)
    selected = np.arange(len(base))
    def miou(hist):
        tp = hist.diagonal(axis1=1, axis2=2)
        return (100 * (draws @ tp) / (draws @ (truth + hist.sum(1) - tp)).clip(1)).mean(1)
    old = miou(base)
    series, counts = {}, {}
    for position, name in enumerate(ARMS):
        raw, valid, won, harmed = changes[:, position].T
        channel = classes[:, position]
        old_count = base.sum(1)[selected, channel]
        absent = truth[selected, channel] == 0
        new_alarm = absent & (old_count < 16) & (old_count + valid >= 16)
        zero_hit = empty[selected, channel] & (won > 0)
        after = miou(base + delta[:, position])
        series[name] = dict(hit=100 * (draws @ hits[:, position]) / len(base),
            confirmed=100 * (draws @ (raw >= 16)) / len(base), recovered=100 * (draws @ (won > 0)) / len(base),
            net=draws @ (won - harmed), full=after, full_change=after - old,
            new_alarms=draws @ new_alarm, whole_miss_recovered=draws @ zero_hit)
        counts[name] = dict(by_class=np.bincount(channel, minlength=11).tolist(), hits=int(hits[:, position].sum()),
            confirmed=int((raw >= 16).sum()), recovered=int((won > 0).sum()),
            valid=int(valid.sum()), won=int(won.sum()), harmed=int(harmed.sum()),
            missed_query_recoveries=int(zero_hit.sum()), absent_alarm_increase=int(new_alarm.sum()))
    series["shift_median"] = {field: np.median([series[name][field] for name in prev.SHIFTS], axis=0)
                              for field in series["joint"]}
    results = {name: {field: interval(values) for field, values in entry.items()} for name, entry in series.items()}
    contrasts = {name: {field: interval(values - series[name][field]) for field, values in series["joint"].items()}
                 for name in [*CONTROLS, "neighbor"]}
    random_hit = 100 * (draws @ uniform) / len(base)
    return dict(images=len(base), uniform=interval(random_hit), joint_minus_uniform=interval(series["joint"]["hit"] - random_hit),
                baseline=interval(old), counts=counts, results=results, joint_minus=contrasts)


def run(stage, workers):
    parts, *data = inputs(stage == "score", workers)
    groups = {}
    for part in ("dense", "syn", "replica"):
        stats = assess(*(values[parts == part] for values in data))
        groups[part] = stats
        print(part, "uniform hit", stats["uniform"], "joint minus", {key: np.round(value["hit"], 3).tolist()
              for key, value in stats["joint_minus"].items()})
        for name in ["joint", *CONTROLS, "neighbor"]:
            print(name, {key: round(value[0], 5) for key, value in stats["results"][name].items()})
    passed = all(groups["dense"]["joint_minus"][name]["hit"][1] > 0 for name in CONTROLS)
    result = dict(groups=groups, screen=passed, code=digest(Path(__file__)), frozen=digest(PUBLIC / "frozen.json"),
                  counts=digest(COUNTS), reference=digest(REFERENCE / "paired.npz"), seed=1234, draws=10000)
    if stage == "score":
        save(REPORT, result)
    else:
        require(compare(result, read(REPORT)), "R32 results changed")
    print("PASS", stage, "joint screen", passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["score", "verify"])
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.stage, args.workers)