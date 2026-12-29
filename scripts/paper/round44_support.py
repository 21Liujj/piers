"""Label-free audit of the text guard's eligibility under historical R16 visual paths."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from round16_labels import ARMS, OUT
from round44_joint import DESIGN, EXPECTED, PUBLIC, digest, fingerprint, guarded, read, require, save

ARCHIVE = PUBLIC / "support.json"
SOURCE = guarded.oof.prior.REFERENCE


def count(record):
    values = []
    for arm, expected in zip(ARMS, record["sha"], strict=True):
        mask = np.load(OUT / arm / (record["key"] + ".npy"), allow_pickle=False)
        require(fingerprint(mask) == expected, "R16 mask mismatch: " + record["key"])
        values.append(np.bincount(mask.ravel(), minlength=13).tolist())
    return values


def transitions(before, after):
    opened = ~before & after
    closed = before & ~after
    return dict(pairs=before.size, opened=int(opened.sum()), closed=int(closed.sum()),
                changed_images=int((before != after).any(1).sum()),
                opened_by_class=opened.sum(0).tolist(), closed_by_class=closed.sum(0).tolist())


def run(stage):
    source = read(SOURCE / "protocol.json")
    frozen = read(SOURCE / "frozen.json")
    rows = source["rows"]
    ids = [row["key"] for row in rows]
    parts = np.asarray([row["part"] for row in rows])
    require(digest(DESIGN) == EXPECTED and source["arms"] == ARMS and guarded.MIN_SUPPORT == 16
            and frozen["protocol"] == digest(SOURCE / "protocol.json")
            and ids == [record["key"] for record in frozen["records"]] and len(set(ids)) == 266, "Input drift")
    if stage == "verify":
        stored = read(ARCHIVE)
        counts = stored["counts"]
    else:
        with ThreadPoolExecutor(6) as executor:
            counts = list(executor.map(count, frozen["records"]))
    area = np.asarray(counts)
    require(area.shape == (266, 4, 13) and area.dtype.kind in "iu" and area.min() >= 0
            and np.all(area.sum(2) == 400 * 2048), "Canonical support drift")
    groups = {}
    for part, size in read(DESIGN)["cohorts"].items():
        require(int((parts == part).sum()) == size, "Wrong stratum")
        eligible = area[parts == part, :, :11] >= guarded.MIN_SUPPORT
        groups[part] = {}
        for origin in ("d12", "d18"):
            effect = transitions(eligible[:, ARMS.index(origin)], eligible[:, ARMS.index("s12")])
            groups[part][origin + "_to_s12"] = effect
            print(part, origin, "to s12: opened, closed, images", effect["opened"], effect["closed"], effect["changed_images"])
    result = dict(scope="Historical R16 canonical predictions only; no ground truth or R44 quality estimates",
                  design=EXPECTED, code=digest(Path(__file__)), reference=digest(SOURCE / "frozen.json"),
                  threshold=guarded.MIN_SUPPORT, arms=ARMS, ids=ids, counts=counts, queries=11, groups=groups)
    if stage == "count" and not ARCHIVE.exists():
        save(ARCHIVE, result)
    require(read(ARCHIVE) == result, "Support audit drift")
    print("PASS", stage, "266 images, 4 historical arms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["count", "verify"])
    run(parser.parse_args().stage)