"""Compare verifier support at fixed R32 image, class and cell decisions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

import round32_review_score as review
from round29_proposals import CACHE, REFERENCE, ROOT, digest, read, require, save
from round9_verify import interval, weights

PUBLIC = ROOT / "results/round33/i1_context"
DESIGN = "2035d88203ea5854917dc91576a7ff19b4f182e2e67be98c423cdba2a475ea3c"
MODES = ["zoom", "circular", "intersection", "union"]
ARCHIVE = PUBLIC / "paired.npz"
REPORT = PUBLIC / "metrics.json"


def collect(task):
    item, cells, classes, views, expected, position = task
    key, hashes = item[:2]
    pred = np.load(CACHE / "d12" / (key + ".npy"), allow_pickle=False)
    require(sha256(pred.tobytes()).hexdigest() == hashes[position], "Different d12: " + key)
    circular = pred.reshape(5, 80, 32, 64).transpose(0, 2, 1, 3)[cells // 32, cells % 32]
    channel = classes[:, None, None]
    first = views == channel
    other = circular == channel
    stack = np.concatenate([views, circular, np.where(first & other, channel, 255),
                            np.where(first | other, channel, 255)])
    delta, changes = review.collect((item, np.tile(cells, 4), np.tile(classes, 4), stack, expected))
    return delta.reshape(4, len(cells), 13, 13), changes.reshape(4, len(cells), 4)


def generate(classes, workers):
    require(not ARCHIVE.exists() and not REPORT.exists(), "Existing R33 archive")
    items, meta = review.jobs(REFERENCE, ROOT.parent / "data")
    position = meta["arms"].index("d12")
    lookup = {item[0]: item for item in items}
    plan = read(review.PLAN)
    cells = np.asarray(plan["cells"]).T
    with np.load(review.PUBLIC / "views.npz", allow_pickle=False) as archive:
        views = archive["labels"]
        locations = archive["cells"]
        require(archive["ids"].tolist() == plan["ids"], "Wrong R32 views")
    with np.load(review.prev.GRID / "cells.npz", allow_pickle=False) as archive:
        missed = archive["missed"]
        require(archive["ids"].tolist() == plan["ids"], "Missing R28 references")
    tasks, offset = [], 0
    for index, key in enumerate(plan["ids"]):
        unique = np.unique(cells[index])
        require(np.array_equal(locations[offset:offset+len(unique)], unique), "View selection drift")
        labels = views[offset + np.searchsorted(unique, cells[index])]
        tasks.append((lookup[key], cells[index], classes[index], labels, missed[index], position))
        offset += len(unique)
    require(offset == len(views), "Unused views")
    with ProcessPoolExecutor(workers) as pool:
        delta, changes = (np.stack(values) for values in zip(*pool.map(collect, tasks)))
    with ARCHIVE.open("xb") as stream:
        np.savez_compressed(stream, ids=plan["ids"], modes=MODES, delta=delta, changes=changes)


def evaluate(parts, base, before, prior_counts, classes, hits, uniform, empty):
    with np.load(ARCHIVE, allow_pickle=False) as archive:
        require(archive["ids"].tolist() == read(review.PLAN)["ids"] and archive["modes"].tolist() == MODES,
                "Order mismatch")
        delta, changes = archive["delta"], archive["changes"]
    for tensor, prior in [(delta, before), (changes, prior_counts)]:
        require(np.array_equal(tensor[:, 0], prior) and np.array_equal(tensor[:, 0] + tensor[:, 1],
                tensor[:, 2] + tensor[:, 3]), "Original or union accounting mismatch")
    require(np.all(changes >= 0) and np.all(delta.sum(-1) == 0)
            and np.all(base[:, None, None] + delta >= 0)
            and np.array_equal(delta.trace(axis1=-1, axis2=-2), changes[..., 2] - changes[..., 3]),
            "Invalid native changes")
    parent = read(review.REPORT)
    joint = review.ARMS.index("joint")
    results = {}
    for name in ("dense", "syn", "replica"):
        subset = parts == name
        draws = weights(int(subset.sum()))
        stats, rates, scores = {}, [], []
        for index, mode in enumerate(MODES):
            increments = delta[subset, index]
            counts = changes[subset, index]
            stats[mode] = review.assess(base[subset], increments, counts, classes[subset],
                                        hits[subset], uniform[subset], empty[subset])
            rates.append(draws @ (counts[:, joint, 2] > 0))
            hist = base[subset] + increments[:, joint]
            tp = hist.diagonal(axis1=1, axis2=2)
            scores.append((100 * (draws @ tp) / (draws @ (hist.sum(1) + hist.sum(2) - tp)).clip(1)).mean(1))
        require(review.compare(stats["zoom"], parent["groups"][name]), "R32 replay mismatch")
        stats["comparison"] = dict(circular_minus_zoom_images=interval(rates[1] - rates[0]),
            circular_minus_zoom_miou=interval(scores[1] - scores[0]),
            missed_by_both=int((hits[subset, joint] & (changes[subset, 3, joint, 2] == 0)).sum()))
        results[name] = stats
        print(name, stats["comparison"])
        for mode in MODES:
            joint_stats = stats[mode]["results"]["joint"]
            print(mode, "joint recovered", stats[mode]["counts"]["joint"]["recovered"],
                  "net", joint_stats["net"][0], "full change", np.round(joint_stats["full_change"], 5))
    return results


def run(stage, workers):
    require(digest(PUBLIC / "design.json") == DESIGN and read(PUBLIC / "design.json")["arms"] == MODES,
            "Changed context design")
    data = review.inputs(False, workers)
    if stage == "score":
        generate(data[4], workers)
    groups = evaluate(*data)
    dense = groups["dense"]
    effect = dense["circular"]["joint_minus"]
    context = dense["comparison"]["circular_minus_zoom_images"][1] > 0
    result = dict(groups=groups, design=DESIGN, code=digest(Path(__file__)), archive=digest(ARCHIVE),
        reference=digest(review.REPORT), d12=digest(REFERENCE / "frozen.json"), seed=1234, draws=10000,
        context_screen=bool(context and dense["circular"]["results"]["joint"]["full_change"][0] >= 0),
        text_screen=all(effect[arm]["recovered"][1] > 0 for arm in ("semantic", "shift_median")))
    if stage == "score":
        save(REPORT, result)
    else:
        require(review.compare(result, read(REPORT)), "R33 results changed")
    print("PASS", stage, "context", result["context_screen"], "text", result["text_screen"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["score", "verify"])
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.stage, args.workers)