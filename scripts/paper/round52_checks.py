"""Independent PalmCity count replay and a sensitivity check for one reviewed pair of views."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

PUBLIC = Path(__file__).resolve().parents[2] / "results/round52"
DEST = PUBLIC / "checks.json"
DRAWS, SEED = 10000, 1234


def check(ok, message):
    if not ok:
        raise ValueError(message)


def matches(x, y):
    if isinstance(x, dict):
        return isinstance(y, dict) and x.keys() == y.keys() and all(matches(v, y[k]) for k, v in x.items())
    if isinstance(x, list):
        return isinstance(y, list) and len(x) == len(y) and all(matches(a, b) for a, b in zip(x, y))
    if isinstance(x, (float, np.floating)):
        return abs(x - y) <= 1e-9
    return x == y


def inputs():
    files = {name: sha256((PUBLIC / name).read_bytes()).hexdigest() for name in
             ("audit.json", "design.json", "review.json", "predictions.json", "protocol.json", "paired.npz", "metrics.json")}
    design, audit, review, report = [json.loads((PUBLIC / (name + ".json")).read_bytes())
                                     for name in ("design", "audit", "review", "metrics")]
    pair = review["pair"]
    check(pair == ["GS__5337", "GS__5338"], "Unexpected reviewed pair")
    with np.load(PUBLIC / "paired.npz", allow_pickle=False) as archive:
        data = dict(archive)
    for field, name in (("intake", "audit.json"), ("lock", "predictions.json"), ("protocol", "protocol.json")):
        check(report[field] == files[name] == data[field].item(), name + " digest")
    check(data["design"].item() == files["design.json"] and report["counts"] == files["paired.npz"]
          and report["code"] == data["code"].item(), "Stale summary")
    rows = audit["records"]
    ids, names = data["ids"].tolist(), data["arms"].tolist()
    check(len(ids) == len(set(ids)) == report["images"] == 84 and ids == design["val"] == [r["key"] for r in rows]
          and set(pair) <= set(ids) and data["gt_sha"].tolist() == [r["gt"] for r in rows]
          and data["rgb_sha"].tolist() == [r["rgb"] for r in rows], "Identity mismatch")
    check(names == design["arms"] and len(set(names)) == len(names) == 12
          and data["classes"].tolist() == report["classes"] == design["classes"]
          and data["regions_order"].tolist() == ["interior", "seam"], "Task mismatch")
    hist = data["regions"]
    check(hist.shape == (84, 12, 2, 13, 13) and hist.dtype == np.int64 and hist.min() >= 0, "Matrix format")
    gt = hist.sum(-1)
    expected = np.array([[row["pixel_counts"][str(c)] for c in range(13)] for row in rows])
    positive = int(np.count_nonzero(expected[:, :11]))
    check(np.all(gt == gt[:, :1]) and np.array_equal(gt[:, 0].sum(1), expected)
          and np.all(gt[:, 0].sum(-1) <= [896 * 512, 128 * 512])
          and expected.sum() == report["valid"] and positive == report["positive"]
          and 84 * 11 - positive == report["negative"], "Native support mismatch")
    pairs = data["pairs"].tolist()
    correct = hist.trace(axis1=-2, axis2=-1).sum(2)
    check(data["edit_columns"].tolist() == ["canonical", "valid", "won", "harmed", "wrong_to_wrong"]
          and {a + "-" + b for a, b in pairs} == set(report["pairs"]), "Contrast mismatch")
    for j, (a, b) in enumerate(pairs):
        edits = data["edits"][:, j]
        check(np.array_equal(correct[:, names.index(a)] - correct[:, names.index(b)], edits[:, 2] - edits[:, 3])
              and np.array_equal(edits[:, 1], edits[:, 2:].sum(1)), "Unbalanced edits")
    return files, pair, ids, names, hist, pairs, report


def resample(ids, pair):
    # Preserve sample order. The second reviewed view inherits the first view's multiplicity.
    units = [key for key in ids if key != pair[1]]
    index = [units.index(pair[0] if key == pair[1] else key) for key in ids]

    def draws(n):
        return np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=DRAWS)

    clustered = draws(len(units))[:, index]
    keep = np.array([key not in pair for key in ids])
    check(len(units) == 83 and keep.sum() == 82 and np.all(np.ptp(clustered[:, ~keep], axis=1) == 0)
          and np.all(clustered.sum(1) == 83 + clustered[:, ids.index(pair[0])]), "Cluster weights")
    return np.vstack([np.ones(len(ids)), draws(len(ids)), clustered, keep])


def metrics(hist, w):
    # Compute IoU from pooled predicted area and false negatives, retaining empty unions as zero.
    def miou(cm):
        hits = cm.diagonal(axis1=1, axis2=2)
        union = w @ (cm.sum(1) + (cm.sum(2) - hits))
        return ((w @ hits) / np.maximum(union, 1)).sum(1) * (100 / 13)

    full = hist[:, 0] + hist[:, 1]
    gt = full.sum(2)[:, :11]
    present = gt > 0
    hits = full.diagonal(axis1=1, axis2=2)
    pred = full.sum(1)[:, :11]
    missing_area = np.where(present, 0, pred)
    alarm = missing_area >= 16
    interior, seam = miou(hist[:, 0]), miou(hist[:, 1])
    recall = (hits[:, :11] / np.maximum(gt, 1)).sum(1)
    return dict(miou=miou(full), seam=seam, interior=interior, seam_minus_interior=seam - interior,
                recall=100 * (w @ recall) / (w @ present.sum(1)), correct=w @ hits.sum(1),
                alarms=w @ alarm.sum(1), fp_absent=w @ missing_area.sum(1),
                fp=w @ (pred - hits[:, :11]).sum(1)), alarm


def calculate():
    files, pair, ids, names, hist, pairs, report = inputs()
    w = resample(ids, pair)
    grouped, reduced = (dict(pairs={}, effects={}) for _ in range(2))

    def replay(values, expected):
        limits = np.percentile(values[1:DRAWS + 1], [2.5, 97.5])
        check(matches([values[0], *limits], expected), "Original estimate or image interval changed")
        return [float(values[0]), *np.percentile(values[DRAWS + 1:-1], [2.5, 97.5]).tolist()], float(values[-1])

    arms, alarms = {}, {}
    for j, name in enumerate(names):
        arms[name], alarms[name] = metrics(hist[:, j], w)
        for key, values in arms[name].items():
            replay(values, report["arms"][name][key])
    for a, b in pairs:
        label = a + "-" + b
        grouped["pairs"][label], reduced["pairs"][label] = {}, {}
        delta = {key: values - arms[b][key] for key, values in arms[a].items()}
        delta["added"] = w @ (alarms[a] & ~alarms[b]).sum(1)
        delta["withdrawn"] = w @ (alarms[b] & ~alarms[a]).sum(1)
        for key, values in delta.items():
            g, r = replay(values, report["pairs"][label][key])
            grouped["pairs"][label][key], reduced["pairs"][label][key] = g, r
    for key in arms["000"]:
        grouped["effects"][key], reduced["effects"][key] = {}, {}
        cube = np.stack([arms[f"{i:03b}"][key] for i in range(8)]).reshape(2, 2, 2, -1)
        for order in (1, 2, 3):
            for axes in combinations(range(3), order):
                label = ":".join("I" + str(axis + 1) for axis in axes)
                array = cube
                for axis in axes:
                    array = np.diff(array, axis=axis)
                g, r = replay(array.mean((0, 1, 2)), report["effects"][key][label])
                grouped["effects"][key][label], reduced["effects"][key][label] = g, r
    return dict(files=files, code=sha256(Path(__file__).read_bytes()).hexdigest(), pair=pair,
                draws=DRAWS, seed=SEED, clustered83=grouped, without_pair82=reduced,
                scope="Sensitivity only. All 84 images retained for point estimates and 83 units resampled with "
                      "replacement. Both reviewed views enter together at full weight. The other 82 images are "
                      "singletons. The unit count does not establish the number of independent sites. The deletion "
                      "check removes both views. Positive queries and alarms are still defined per image and class.",
                scale="New minus old. IoU and recall in percentage points. Other changes in counts. Clustered arrays "
                      "are point, 2.5th and 97.5th percentiles. Deletion entries are point estimates only.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("compute", "verify"))
    args = parser.parse_args()
    result = calculate()
    if args.stage == "compute":
        with DEST.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
    check(matches(result, json.loads(DEST.read_bytes())), "Sensitivity replay drift")
    print("PASS PalmCity sensitivity 111-000 mIoU", result["clustered83"]["pairs"]["111-000"]["miou"],
          "omit both", result["without_pair82"]["pairs"]["111-000"]["miou"])
