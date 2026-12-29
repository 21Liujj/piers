"""Native scoring for frozen R39 replacement frames, paired within each location stratum."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import round39_frames as frames
from round36_residual_score import assess
from round37_oof import collect, compare
from round38_guard import compare_guard, screens
from round39_frames import ARMS, LOCK, PLAN, PUBLIC, ROOT, digest, read, require, save

COUNTS = PUBLIC / "paired.npz"
REPORT = PUBLIC / "metrics.json"
CFG = ROOT / "configs/piers/paper20261109/tasks.json"


def inputs():
    protocol = read(PLAN)
    lock = read(LOCK)
    rows = protocol["items"]
    ids = [row["image_id"] for row in rows]
    require(protocol == frames.specification() and lock["protocol"] == digest(PLAN)
            and lock["grid"] == digest(PUBLIC / "grid.json") and lock["calls"] == 18 * len(ids)
            and read(PUBLIC / "grid.json")["grid"] == digest(frames.GRID)
            and set(lock["records"]) == set(ids), "Incomplete or changed frame lock")
    mapping = read(CFG)["synpass13"]["map"]
    samples = {row["image_id"]: row for row in read(frames.INDEX)["samples"]}
    tasks = []
    for row in rows:
        key = row["image_id"]
        entry = samples[key]
        path = Path(entry["GT"]["path"])
        require(entry["GT"]["root"] == "data" and entry["original_size"] == [2048, 1024]
                and path.parts[:2] == ("SynPASS", "semantic") and ".." not in path.parts
                and path.parent.name == row["route"], "Wrong label grid")
        record = lock["records"][key]
        item = (key, [record["base"]], None, ROOT.parent / "data" / path, entry["GT_sha256"], 1024, mapping)
        tasks.append((item, record["sha"]))
    return rows, np.array(ids), tasks


def count_one(task):
    folder, item, expected = task
    path = folder / (item[0] + ".npz")
    with np.load(path, allow_pickle=False) as archive:
        masks = archive["pred"]
        require(np.array_equal(masks[len(ARMS):], frames.guarded.guard(masks[0], masks[:len(ARMS)])),
                "Different support constraint: " + item[0])
    return collect((path, item, expected, 2 * len(ARMS)))


def run(stage, workers):
    rows, ids, tasks = inputs()
    if stage == "score":
        require(not COUNTS.exists() and not REPORT.exists(), "Existing R39 results")
        folder = frames.OUT / "predictions_full"
        if not folder.exists():
            folder = frames.MASKS
        with ProcessPoolExecutor(workers) as pool:
            hist, changes, area = (np.stack(values) for values in zip(*pool.map(
                count_one, [(folder, item, expected) for item, expected in tasks])))
        with COUNTS.open("xb") as stream:
            np.savez_compressed(stream, ids=ids, arms=ARMS, routes=[row["route"] for row in rows],
                hist=hist, changes=changes, area=area, lock=digest(LOCK), config=digest(CFG))
    with np.load(COUNTS, allow_pickle=False) as archive:
        require(np.array_equal(archive["ids"], ids) and archive["arms"].tolist() == ARMS
                and archive["routes"].tolist() == [row["route"] for row in rows]
                and archive["lock"].item() == digest(LOCK) and archive["config"].item() == digest(CFG),
                "Changed ledger")
        hist, changes, area = archive["hist"], archive["changes"], archive["area"]
    correct = hist.trace(axis1=2, axis2=3)
    require(hist.shape == (166, 2 * len(ARMS), 13, 13) and hist.min() >= 0
            and np.array_equal(hist[:, 0], hist[:, len(ARMS)]) and np.all(hist.sum(3) == hist[:, :1].sum(3))
            and np.all(area.sum(1) == 400 * 2048) and changes.min() >= 0
            and np.all(changes[:, :, 2:].sum(2) <= changes[:, :, 1])
            and np.array_equal(correct - correct[:, :1], changes[:, :, 2] - changes[:, :, 3]), "Invalid counts")
    groups = {}
    for part in ("syn", "replica"):
        use = np.array([row["part"] == part for row in rows])
        before, after = np.split(hist[use], 2, axis=1)
        original, guarded = np.split(changes[use], 2, axis=1)
        base = assess(ids[use], before, original, area[use])
        constrained = assess(ids[use], after, guarded, area[use])
        differences = compare_guard(before, after, area[use])
        contrast = base["joint_minus"]
        groups[part] = dict(unguarded=base, guarded=constrained, effects=differences,
            screens=screens(constrained), unguarded_miou=all(contrast[ref]["miou"][1] > 0
            for ref in ("raw", "half_turn", "shift_median")))
        print(part, "positive/negative", constrained["positive"], constrained["negative"], "screens", screens(constrained))
        print("guarded vs raw", differences["versus_raw"], "guard vs no guard", differences["versus_r37"])
        print("guarded controls", {name: np.round(constrained["joint_minus"][name]["recall"], 5).tolist()
              for name in ("half_turn", "shift_median")})
    result = dict(groups=groups, counts=digest(COUNTS), code=digest(Path(__file__)),
                  changed_weather=sum(row["weather_changed"] for row in rows), seed=1234, draws=10000)
    if stage == "score":
        save(REPORT, result)
    else:
        require(compare(result, read(REPORT)), "R39 replay drift")
    print("PASS", stage, "166 replacement frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["score", "verify"])
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.stage, args.workers)