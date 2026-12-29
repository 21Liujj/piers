"""R40 native paired scoring after locking canonical transfers for all rankers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from round9_verify import interval, weights
from round16_labels import verify as verify_reference
from round29_proposals import original
from round40_matched import (ARMS, LOCK, LONGITUDE, MIN_SUPPORT, OUT, PUBLIC, WORDS,
                             digest, parent, protocol, read, require, save)

COUNTS = PUBLIC / "paired.npz"
REPORT = PUBLIC / "metrics.json"
CONTROLS = ("semantic", "word_median", "longitude_median")


def choices(key, record, raw):
    path = OUT / (key + ".npz")
    require(digest(path) == record["sha"], "Changed edit decisions: " + key)
    with np.load(path, allow_pickle=False) as archive:
        pixels = archive["indices"]
        src, dst = archive["src"].astype(int), archive["dst"].astype(int)
        keep = np.unpackbits(archive["selected"], axis=1, count=len(pixels)).astype(bool)
    area = np.bincount(raw.ravel(), minlength=13)
    pair = src * 11 + dst
    counts = np.bincount(pair, minlength=121)
    require(keep.shape == (len(ARMS), record["candidates"]) and not keep[0].any()
            and np.all(np.diff(pixels) > 0) and np.all((pixels >= 0) & (pixels < raw.size))
            and np.array_equal(raw.ravel()[pixels], src) and counts.tolist() == record["transfers"]
            and np.all((src != dst) & (dst < 11) & (src < 11))
            and np.all((area[src] >= MIN_SUPPORT) & (area[dst] >= MIN_SUPPORT)), "Bad candidate ledger")
    require(all(np.array_equal(np.bincount(pair[selection], minlength=121), counts // 2)
                for selection in keep[1:]), "Directed budget mismatch")
    return pixels, src, dst, keep, area


def collect(task):
    item, record = task
    key = item[0]
    raw = original(key, item[1][0])
    pixels, src, dst, keep, area = choices(key, record, raw)
    gt = parent.prior.truth(item)
    rows = np.arange(len(gt)) * 400 // len(gt)
    valid = gt < 13
    baseline = np.bincount(13 * gt[valid].astype(int) + raw[rows][valid], minlength=169).reshape(13, 13)
    owner = np.full(raw.size, -1, np.int32)
    owner[pixels] = np.arange(len(pixels))
    native = owner.reshape(raw.shape)[rows]
    take = valid & (native >= 0)
    index = native[take]
    actual = gt[take].astype(int)
    old = actual * 13 + src[index]
    new = actual * 13 + dst[index]
    corrected = actual == dst[index]
    harmed = actual == src[index]
    hist, changes = [], []
    for selection in keep:
        active = selection[index]
        delta = np.bincount(new[active], minlength=169) - np.bincount(old[active], minlength=169)
        hist.append(baseline + delta.reshape(13, 13))
        changes.append([selection.sum(), active.sum(), (active & corrected).sum(), (active & harmed).sum(),
                        (selection != keep[1]).sum()])
    return np.stack(hist), np.asarray(changes), area


def ledger(create, workers):
    items, _, meta, _, ids, head = parent.inputs()
    lock = read(LOCK)
    records = lock["records"]
    require(lock["protocol"] == protocol() and list(records) == ids.tolist()
            and all(records[key]["head"] == fold for key, fold in zip(ids, head)), "Changed fold or method")
    pairs = np.asarray([records[key]["transfers"] for key in ids])
    budget = (pairs // 2).sum(1)
    require(np.array_equal(pairs.sum(1), [records[key]["candidates"] for key in ids]) and
            np.array_equal(budget, [records[key]["budget"] for key in ids]), "Candidate totals")
    if create:
        require(not COUNTS.exists() and not REPORT.exists(), "Existing R40 results")
        with ProcessPoolExecutor(workers) as pool:
            hist, changes, area = (np.stack(field) for field in zip(*pool.map(
                collect, [(item, records[item[0]]) for item in items])))
        with COUNTS.open("xb") as stream:
            np.savez_compressed(stream, ids=ids, head=head, hist=hist, changes=changes, area=area,
                                arms=ARMS, lock=digest(LOCK))
    with np.load(COUNTS, allow_pickle=False) as archive:
        require(np.array_equal(archive["ids"], ids) and archive["arms"].tolist() == ARMS
                and archive["lock"].item() == digest(LOCK) and np.array_equal(archive["head"], head), "Ledger order")
        hist, changes, area = archive["hist"], archive["changes"], archive["area"]
    with np.load(parent.prior.REFERENCE / "paired.npz", allow_pickle=False) as archive:
        reference = dict(archive)
    verify_reference(reference, meta)
    hits = hist.trace(axis1=2, axis2=3)
    require(np.array_equal(hist[:, 0], reference["hist"][:, 0]) and hist.min() >= 0
            and np.all(hist.sum(3) == hist[:, :1].sum(3)) and np.all(area.sum(1) == 400 * 2048)
            and np.all(changes[:, 1:, 0] == budget[:, None]) and not changes[:, 0, :4].any()
            and np.all(changes[:, :, 2:4].sum(2) <= changes[:, :, 1])
            and np.array_equal(hits - hits[:, :1], changes[:, :, 2] - changes[:, :, 3]), "Pixel accounting")
    return np.asarray(meta["part"]), ids, head, hist, changes, area


def assess(ids, hist, changes, area):
    draws = weights(len(ids))
    truth = hist[:, 0].sum(2)
    positive = truth[:, :11] > 0
    supported = positive & (area[:, :11] >= MIN_SUPPORT)
    absent = ~positive
    old_alarms = absent & (hist[:, 0].sum(1)[:, :11] >= MIN_SUPPORT)
    old_tp = hist[:, 0].diagonal(axis1=1, axis2=2)[:, :11]
    values, details = {}, {}
    for index, arm in enumerate(ARMS):
        matrix = hist[:, index]
        tp = matrix.diagonal(axis1=1, axis2=2)
        pred = matrix.sum(1)
        iou = 100 * (draws @ tp) / (draws @ (truth + pred - tp)).clip(1)
        recall = tp[:, :11] / truth[:, :11].clip(1)
        alarm = absent & (pred[:, :11] >= MIN_SUPPORT)
        require(np.array_equal(old_tp[positive & ~supported], tp[:, :11][positive & ~supported]),
                "Unscheduled low-support edit")
        raw, valid, won, lost, swapped = changes[:, index].T
        values[arm] = dict(miou=iou.mean(1), mask11=iou[:, :11].mean(1),
            supported_recall=100 * (draws @ (recall * supported).sum(1)) / (draws @ supported.sum(1)),
            recall=100 * (draws @ recall.sum(1)) / (draws @ positive.sum(1)),
            fp=draws @ (pred[:, :11] - tp[:, :11]).sum(1), net=draws @ (won - lost),
            valid=draws @ valid, alarms=draws @ alarm.sum(1), added=draws @ (alarm & ~old_alarms).sum(1),
            withdrawn=draws @ (old_alarms & ~alarm).sum(1))
        details[arm] = dict(iou=iou[0].tolist(), won=int(won.sum()), harmed=int(lost.sum()),
            raw=int(raw.sum()), membership_diff_vs_semantic=int(swapped.sum()),
            class_recall=(100 * (recall * supported).sum(0) / supported.sum(0).clip(1)).tolist())
    for name, controls in (("word_median", WORDS), ("longitude_median", LONGITUDE)):
        values[name] = {field: np.median([values[arm][field] for arm in controls], axis=0)
                        for field in values["joint"]}
        details[name] = {}
    for name, series in values.items():
        details[name].update({field: interval(vector) for field, vector in series.items()})
    comparisons = {name: {field: interval(vector - values[name][field])
                   for field, vector in values["joint"].items()} for name in ("raw", *CONTROLS, "text_only", "roll_16")}
    rank = all(comparisons[name]["supported_recall"][1] > 0 for name in CONTROLS)
    safe = all(comparisons["semantic"][field][0] <= 0 for field in ("fp", "added"))
    return dict(images=len(ids), positive=int(positive.sum()), negative=int(absent.sum()),
        supported=int(supported.sum()), supported_by_class=supported.sum(0).tolist(), arms=details,
        joint_minus=comparisons, rank_screen=rank, risk_screen=safe, screen=rank and safe)


def run(stage, workers):
    parts, ids, head, hist, changes, area = ledger(stage == "score", workers)
    groups = {}
    for part in ("dense", "syn", "replica"):
        use = parts == part
        stats = assess(ids[use], hist[use], changes[use], area[use])
        groups[part] = stats
        print(part, "supported", stats["supported"], "budget", stats["arms"]["joint"]["raw"],
              "ranking / risk", stats["rank_screen"], stats["risk_screen"])
        for arm in ("raw", "semantic", "joint", "word_median", "longitude_median", "text_only"):
            print(arm, {field: round(stats["arms"][arm][field][0], 5) for field in
                        ("supported_recall", "miou", "net", "valid", "fp", "added")})
        print("supported recall delta", {name: np.round(entry["supported_recall"], 5).tolist()
              for name, entry in stats["joint_minus"].items()})
    result = dict(groups=groups, code=digest(Path(__file__)), counts=digest(COUNTS),
                  reference=digest(parent.prior.REFERENCE / "paired.npz"), seed=1234, draws=10000,
                  screen=groups["dense"]["screen"], folds=parent.points(hist, head, ARMS))
    if stage == "score":
        save(REPORT, result)
    else:
        require(parent.compare(result, read(REPORT)), "R40 replay mismatch")
    print("PASS", stage, "primary screen", result["screen"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["score", "verify"])
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.stage, args.workers)