"""R34 projection of external SAM2 support into the nominated semantic blind spots."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

import round32_review_score as review
import round34_sam as sam
from round9_verify import weights
from round11_active import digest, read, require
from round11_lite import save
from round20_i1_wild import compare

DECISIONS = sam.OUT / "edits.npz"
COUNTS = sam.OUT / "paired.npz"
REPORT = sam.OUT / "metrics.json"


def contours(plan, unique):
    lock = read(sam.FROZEN)
    require(lock["design"] == sam.DESIGN and lock["weights"] == sam.EXPECTED
            and lock["code"] == digest(Path(sam.__file__)) and lock["features"] == digest(sam.FEATURES)
            and lock["reference"] == digest(review.REFERENCE / "frozen.json")
            and lock["source"] == digest(review.PLAN), "SAM provenance")
    with np.load(sam.FEATURES, allow_pickle=False) as archive:
        require(archive["ids"].tolist() == plan["ids"] and np.array_equal(archive["cells"], np.concatenate(unique)),
                "Different SAM view order")
        quality, stability, votes, bits = (archive[key] for key in ("quality", "stability", "votes", "bits"))
    require(quality.shape == stability.shape == (lock["contexts"], 108)
            and votes.shape == (*quality.shape, 13) and bits.shape == (*quality.shape, 80, 8)
            and np.isfinite(quality).all() and np.all((stability >= 0) & (stability <= 1)), "SAM layout")
    outside = votes.sum(2)
    inside = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)[bits].sum((2, 3))
    accepted = (quality >= .8) & (stability >= .9) & (outside >= 64) & (inside >= 16)
    winner = votes.argmax(2)
    strict = 5 * votes.max(2).astype(np.int64) >= 4 * outside
    cells = np.asarray(plan["cells"]).T
    classes = np.asarray(plan["classes"]).T
    result = np.zeros((len(cells), 2, len(review.ARMS), 80, 8), np.uint8)
    offset = 0
    for index, locations in enumerate(unique):
        for arm, local in enumerate(np.searchsorted(locations, cells[index])):
            position = offset + local
            allow = accepted[position] & (winner[position] == classes[index, arm])
            for mode, selected in enumerate((allow, allow & strict[position])):
                result[index, mode, arm] = np.bitwise_or.reduce(bits[position, selected], axis=0, initial=0)
        offset += len(locations)
    return result


def freeze(plan, unique):
    require(not DECISIONS.exists(), "Existing edits")
    masks = np.unpackbits(contours(plan, unique), axis=-1).astype(bool)
    cells, classes = np.asarray(plan["cells"]).T, np.asarray(plan["classes"]).T
    refs = read(review.REFERENCE / "frozen.json")["records"]
    position = read(review.REFERENCE / "protocol.json")["arms"].index("d12")
    hashes = {item["key"]: item["sha"][position] for item in refs}
    with np.load(review.PUBLIC / "views.npz", allow_pickle=False) as archive:
        zoom = archive["labels"]
    output = []
    offset = 0
    for index, (key, locations) in enumerate(zip(plan["ids"], unique, strict=True)):
        full = np.load(sam.VIS / "d12" / (key + ".npy"), allow_pickle=False)
        require(sha256(full.tobytes()).hexdigest() == hashes[key], "Circular prediction mismatch")
        channel = classes[index, :, None, None]
        selected = cells[index]
        ring = full.reshape(5, 80, 32, 64).transpose(0, 2, 1, 3)[selected // 32, selected % 32] == channel
        local = zoom[offset + np.searchsorted(locations, selected)] == channel
        offset += len(locations)
        loose, contour = masks[index]
        output.append(np.packbits(np.stack([loose, contour, contour & local, contour & ring,
                                            contour & (ring | local)]), axis=-1))
    bits = np.stack(output)
    with DECISIONS.open("xb") as stream:
        np.savez_compressed(stream, bits=bits, ids=plan["ids"], modes=sam.MODES, frozen=digest(sam.FROZEN),
                            code=digest(Path(__file__)))
    print("PASS frozen", bits.shape, "active joint images", bits[:, :, review.ARMS.index("joint")].any((2, 3)).sum(0))


def collect(task):
    item, cells, classes, bits, expected = task
    views = np.where(np.unpackbits(bits, axis=-1), classes[None, :, None, None], 255).astype(np.uint8)
    count = len(sam.MODES)
    delta, changes = review.collect((item, np.tile(cells, count), np.tile(classes, count),
                                     views.reshape(-1, 80, 64), expected))
    return delta.reshape(count, len(cells), 13, 13), changes.reshape(count, len(cells), 4)


def ledgers(plan, unique, create, workers):
    with np.load(DECISIONS, allow_pickle=False) as archive:
        require(archive["frozen"].item() == digest(sam.FROZEN) and archive["modes"].tolist() == sam.MODES
                and archive["ids"].tolist() == plan["ids"] and archive["code"].item() == digest(Path(__file__)),
                "Edit protocol changed")
        bits = archive["bits"]
    require(np.array_equal(bits[:, :2], contours(plan, unique)) and not (bits[:, 1] & ~bits[:, 0]).any()
            and np.array_equal(bits[:, 2] | bits[:, 3], bits[:, 4]) and not (bits[:, 4] & ~bits[:, 1]).any(),
            "Different contour decisions")
    if create:
        require(not COUNTS.exists() and not REPORT.exists(), "Existing R34 results")
        items, _ = review.jobs(review.REFERENCE, review.ROOT.parent / "data")
        lookup = {item[0]: item for item in items}
        cells, classes = np.asarray(plan["cells"]).T, np.asarray(plan["classes"]).T
        with np.load(review.prev.GRID / "cells.npz", allow_pickle=False) as archive:
            require(archive["ids"].tolist() == plan["ids"], "Different expected labels")
            missed = archive["missed"]
        tasks = [(lookup[key], cells[index], classes[index], bits[index], missed[index])
                 for index, key in enumerate(plan["ids"])]
        with ProcessPoolExecutor(workers) as pool:
            delta, changes = (np.stack(values) for values in zip(*pool.map(collect, tasks)))
        with COUNTS.open("xb") as stream:
            np.savez_compressed(stream, ids=plan["ids"], delta=delta, changes=changes, decisions=digest(DECISIONS))
    with np.load(COUNTS, allow_pickle=False) as archive:
        require(archive["ids"].tolist() == plan["ids"] and archive["decisions"].item() == digest(DECISIONS),
                "Changed mask archive")
        delta, changes = archive["delta"], archive["changes"]
    require(np.all(delta.sum(-1) == 0) and np.array_equal(delta.trace(axis1=-2, axis2=-1),
            changes[..., 2] - changes[..., 3]) and np.array_equal(np.unpackbits(bits, axis=-1).sum((-1, -2)),
            changes[..., 0]), "Pixel total mismatch")
    return delta, changes


def run(stage, workers):
    plan, unique = sam.inputs()
    if stage == "freeze":
        freeze(plan, unique)
        return
    parts, base, _, _, classes, hits, uniform, empty = review.inputs(False, workers)
    delta, changes = ledgers(plan, unique, stage == "score", workers)
    require(np.all(base[:, None, None] + delta >= 0), "Negative confusion counts")
    groups = {}
    for part in ("dense", "syn", "replica"):
        subset = parts == part
        stats = {}
        for index, mode in enumerate(sam.MODES):
            diff = delta[subset, index]
            block = review.assess(base[subset], diff, changes[subset, index], classes[subset],
                                  hits[subset], uniform[subset], empty[subset])
            hist = base[subset, None] + diff
            tp = hist.diagonal(axis1=-1, axis2=-2).sum(2)
            accuracy = 100 * tp.sum(0) / base[subset].sum()
            block["accuracy"] = dict(zip(review.ARMS, accuracy.tolist()))
            block["baseline_accuracy"] = float(100 * base[subset].trace(axis1=1, axis2=2).sum() / base[subset].sum())
            stats[mode] = block
            counts = block["counts"]["joint"]
            print(part, mode, "wins/harms/recovery", counts["won"], counts["harmed"], counts["recovered"],
                  "mIoU pp", np.round(block["results"]["joint"]["full_change"], 6))
        groups[part] = stats
    dense = groups["dense"]["contour"]
    primary = dense["results"]["joint"]
    passed = primary["full_change"][1] > 0 and primary["net"][0] > 0 and primary["new_alarms"][0] == 0
    passed &= all(dense["joint_minus"][name]["full"][1] > 0 for name in ("semantic", "shift_median"))
    result = dict(groups=groups, screen=bool(passed), counts=digest(COUNTS), reference=digest(review.REPORT),
                  seed=1234, draws=10000)
    if stage == "score":
        save(REPORT, result)
    else:
        require(compare(result, read(REPORT)), "R34 results drift")
    print("PASS", stage, "screen", passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score", "verify"])
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.stage, args.workers)