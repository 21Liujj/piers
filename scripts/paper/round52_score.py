"""PIERS R52. Paired native PalmCity scoring and offline replay with the R48/R49 estimands."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

import round52_intake as intake
import round52_predict as prediction
from round11_active import ROOT, digest, read, require
from round48_49_score import FIELDS, demand, factorial, fingerprint, interval, iou, pooled, weights
from round48_49_predict import write

COUNTS = intake.PUBLIC / "paired.npz"
REPORT = intake.PUBLIC / "metrics.json"
N, W, H = 84, 1024, 512
X = (2 * np.arange(W) + 1) * 2048 // (2 * W)
Y = (2 * np.arange(H) + 1) * 400 // (2 * H)
SEAM = (np.arange(W) < W // 16) | (np.arange(W) >= W - W // 16)
FAC = [f"{i:03b}" for i in range(8)]
ARMS = list(prediction.ARMS)
INDEX = {a: i for i, a in enumerate(ARMS)}
EDGES = [[(f"{i | bit:03b}", FAC[i]) for i in range(8) if not i & bit] for bit in (4, 2, 1)]
POLICIES = ["active", "uniform"]
RECIPIENT = dict(EDGES[0] + [("D18T", "D18"), ("active", "011"), ("uniform", "011")])
PAIRS = list(dict.fromkeys([*factorial.PAIRS, *sum(EDGES, []), ("D18T", "D18"), ("active", "uniform"),
                            ("active", "011"), ("uniform", "011"), ("active", "111"), ("uniform", "111")]))


def metadata():
    audit = intake.verify()
    prediction.verify()
    rows = audit["records"]
    records = read(prediction.LOCK)["records"]
    ids = [r["key"] for r in rows]
    require(ids == list(records) == read(intake.DESIGN)["val"] and len(ids) == len(set(ids)) == N, "Sample drift")
    require(len(ARMS) == 12 and set(ARMS) == set(FAC + POLICIES + ["D18", "D18T"]), "Arm drift")
    tasks = ROOT / "configs/piers/paper20261109/tasks.json"
    meta = dict(ids=ids, arms=ARMS, pairs=PAIRS, edit_columns=FIELDS, regions_order=["interior", "seam"],
                policies=POLICIES, coverage_columns=["possible", "selected_possible", "full_changes", "selected_changes"],
                classes=read(tasks)["densepass13"]["classes"], gt_sha=[r["gt"] for r in rows],
                rgb_sha=[r["rgb"] for r in rows], lock=digest(prediction.LOCK), protocol=digest(prediction.SPEC),
                intake=digest(intake.REPORT), design=digest(intake.DESIGN), code=digest(Path(__file__)),
                reference=digest(Path(factorial.__file__)), tasks=digest(tasks),
                scorer49=digest(Path(__file__).with_name("round48_49_score.py")),
                bootstrap=digest(Path(__file__).with_name("round9_verify.py")))
    return meta, rows, records


def collect(task):
    key, record = task
    masks = {}
    for group, arms in prediction.GROUPS.items():
        with np.load(prediction.OUT / group / (key + ".npz"), allow_pickle=False) as archive:
            require(set(archive.files) == set(arms), "Mask set drift")
            for arm in arms:
                mask = archive[arm]
                require(fingerprint(mask) == record["sha"][arm], "Prediction changed " + key + "/" + arm)
                masks[arm] = mask
    areas = np.stack([np.bincount(masks[name].ravel(), minlength=13) for name in ARMS]).astype(np.int64)
    for arm, base in RECIPIENT.items():
        changed = masks[arm] != masks[base]
        require(np.all(areas[INDEX[base], masks[arm][changed]] >= 16), "Unsupported recipient")
    covered = []
    possible = np.asarray(record["counts"])
    delta = masks["111"] != masks["011"]
    for policy in POLICIES:
        selected = demand.write_mask(np.asarray(record["columns"][policy]))
        require(not np.any((masks[policy] != masks["011"]) & ~selected), "Sparse write leak")
        covered.append([possible.sum(), possible[selected[::80, ::64]].sum(), delta.sum(), (delta & selected).sum()])
    truth = intake.truth(key)
    require(truth.shape == (H, W) and truth.dtype == np.uint8 and np.all((truth < 13) | (truth == 255)),
            "Unexpected native grid")
    valid = truth < 13
    labels = truth[valid]
    offset = (truth.astype(np.int32) * 13 + 169 * SEAM)[valid]
    native, regions = {}, []
    for arm in ARMS:
        projected = masks[arm][np.ix_(Y, X)]
        require(sha256(projected.tobytes()).hexdigest() == record["native"][arm], "Native drift: " + arm)
        native[arm] = projected[valid]
        regions.append(np.bincount(offset + native[arm], minlength=338).reshape(2, 13, 13))
    edits = []
    for new, old in PAIRS:
        different = native[new] != native[old]
        won = (different & (native[new] == labels)).sum()
        harmed = (different & (native[old] == labels)).sum()
        changed = different.sum()
        edits.append([(masks[new] != masks[old]).sum(), changed, won, harmed, changed - won - harmed])
    return (np.stack(regions).astype(np.int64), areas, np.asarray(edits, dtype=np.int64),
            np.asarray(covered, dtype=np.int64))


def validate(data, meta, rows):
    require(all(np.array_equal(data[k], value) for k, value in meta.items()), "Metadata drift")
    shapes = dict(regions=(N, len(ARMS), 2, 13, 13), areas=(N, len(ARMS), 13),
                  edits=(N, len(PAIRS), len(FIELDS)), coverage=(N, 2, 4))
    for name, shape in shapes.items():
        a = data[name]
        require(a.shape == shape and a.dtype == np.int64 and a.min() >= 0, "Invalid count array " + name)
    regions, areas, edits, covered = (data[k] for k in shapes)
    support = regions.sum(-1)
    masses = support[:, 0].sum(1)
    require(np.all(support == support[:, :1]) and np.all(areas.sum(-1) == 400 * 2048)
            and np.all(support[:, 0].sum(-1) <= H * np.array([W - 128, 128])), "Support drift")
    expected = [[r["pixel_counts"][str(i)] for i in range(13)] for r in rows]
    require(np.array_equal(masses, expected), "Intake label mismatch")
    require(np.all(covered[:, 0, 1] >= covered[:, 1, 1]) and np.all(covered[:, :, 1] <= covered[:, :, 0])
            and np.all(covered[:, :, 3] <= covered[:, :, 2])
            and np.all(covered[:, :, 2] == edits[:, PAIRS.index(("111", "011")), 0, None]), "Coverage drift")
    for i, name in enumerate(POLICIES):
        require(np.all(edits[:, PAIRS.index((name, "011")), 0] <= covered[:, i, 1]), "Selection bound")
    hits = regions.sum(2).diagonal(axis1=-2, axis2=-1)
    correct = hits.sum(-1)
    for j, (new, old) in enumerate(PAIRS):
        after, before = INDEX[new], INDEX[old]
        part = edits[:, j]
        require(np.array_equal(correct[:, after] - correct[:, before], part[:, 2] - part[:, 3])
                and np.array_equal(part[:, 1], part[:, 2:].sum(1))
                and np.all(part[:, 1] <= masses.sum(1)) and np.all(part[:, 0] <= 400 * 2048), "Edit mismatch")
        if RECIPIENT.get(new) == old:
            low = areas[:, before] < 16
            require(np.all(areas[:, after][low] <= areas[:, before][low])
                    and np.all(hits[:, after][low] <= hits[:, before][low]), "Support veto drift")


def ledger(stage, workers):
    meta, rows, records = metadata()
    if stage in ("score", "recount"):
        require(stage != "score" or not COUNTS.exists() and not REPORT.exists(), "Existing results")
        for row in rows:
            path = intake.DATA / "gt" / "val" / (row["key"] + ".png")
            require(digest(path) == row["gt"], "Ground truth changed " + row["key"])
        with ProcessPoolExecutor(workers) as pool:
            results = pool.map(collect, records.items())
            regions, areas, edits, covered = [np.stack(items) for items in zip(*results, strict=True)]
        counted = dict(regions=regions, areas=areas, edits=edits, coverage=covered, **meta)
        validate(counted, meta, rows)
        if stage == "score":
            with COUNTS.open("xb") as stream:
                np.savez_compressed(stream, **counted)
    with np.load(COUNTS, allow_pickle=False) as archive:
        data = dict(archive)
    validate(data, meta, rows)
    if stage == "recount":
        require(all(np.array_equal(data[k], a) for k, a in counted.items()), "Native recount drift")
    return data


def sensitivity(full, w, recall, positive):
    # PalmCity traffic light may include supports. Merge both GT and predictions for this check only.
    assignment = np.eye(12, dtype=np.int64)[[0, 1, 2, 3, 4, 5, 5, 6, 7, 8, 9, 10, 11]]
    combined = assignment.T @ full @ assignment
    require(np.array_equal(combined.sum((-1, -2)), full.sum((-1, -2))), "Merged mass changed")
    merged = iou(w, combined).mean(2)
    leave = 1 - np.eye(len(full))
    reduced = dict(miou=iou(leave, full).mean(2),
                   recall=100 * pooled(leave, recall.sum(2)) / (leave @ positive.sum(1))[:, None])
    result = {}
    for a, b in PAIRS:
        i, j = INDEX[a], INDEX[b]
        row = dict(merged_miou=interval(merged[:, i] - merged[:, j]))
        for name, series in reduced.items():
            values = series[:, i] - series[:, j]
            row[name + "_leave_one_range"] = [float(values.min()), float(values.max())]
        result[a + "-" + b] = row
    return dict(pairs=result, effects=effects({"merged_miou": merged})["merged_miou"])


def effects(series):
    # R44 lists the I1 toggle first. Selecting by name avoids swapping I1 and I3.
    indices = [INDEX[name] for name in factorial.ARMS[:8]]
    result = {}
    for metric, values in series.items():
        vectors = {label: values[:, indices] @ c for label, c in factorial.EFFECTS.items()}
        for axis, edges in enumerate(EDGES, 1):
            average = np.mean([values[:, INDEX[a]] - values[:, INDEX[b]] for a, b in edges], axis=0)
            require(np.allclose(average, vectors["I" + str(axis)], atol=1e-9, rtol=0), "Factor direction")
        delta = sum(vectors[name] for name in ("I1", "I2", "I3")) + vectors["I1:I2:I3"] / 4
        require(np.allclose(delta, values[:, INDEX["111"]] - values[:, INDEX["000"]], atol=1e-9, rtol=0),
                "Factorial identity")
        result[metric] = {label: interval(x) for label, x in vectors.items()}
    return result


def summarize(data):
    regions = data["regions"]
    w = weights(len(regions))
    full = regions.sum(2)
    counts = full[:, 0].sum(-1)
    truth = counts[:, :11]
    positive = truth > 0
    marginal = w @ positive.sum(1)
    require(np.all(marginal > 0), "No positive queries")
    hits = full.diagonal(axis1=-2, axis2=-1)
    predicted = full.sum(-2)[:, :, :11]
    absent_area = predicted * ~positive[:, None]
    alarm = absent_area >= 16
    recall = hits[..., :11] / truth[:, None].clip(1)
    by_class = iou(w, full)
    series = dict(miou=by_class.mean(2), recall=100 * pooled(w, recall.sum(2)) / marginal[:, None],
                  seam=iou(w, regions[:, :, 1]).mean(2), interior=iou(w, regions[:, :, 0]).mean(2),
                  correct=pooled(w, hits.sum(2)), fp=pooled(w, (predicted - hits[:, :, :11]).sum(2)),
                  alarms=pooled(w, alarm.sum(2)), fp_absent=pooled(w, absent_area.sum(2)))
    series["seam_minus_interior"] = series["seam"] - series["interior"]
    stats = {}
    for name, index in INDEX.items():
        row = {key: interval(values[:, index]) for key, values in series.items()}
        row.update(iou=by_class[0, index].tolist(),
                   query_recall=(100 * recall[:, index].sum(0) / positive.sum(0).clip(1)).tolist(),
                   fp_by_class=(predicted[:, index] - hits[:, index, :11]).sum(0).tolist(),
                   alarm_by_class=alarm[:, index].sum(0).tolist(),
                   absent_area_by_class=absent_area[:, index].sum(0).tolist())
        stats[name] = row
    pairs = {}
    edits = pooled(w, data["edits"])
    for j, (new, old) in enumerate(PAIRS):
        a, b = INDEX[new], INDEX[old]
        pair = {key: interval(values[:, a] - values[:, b]) for key, values in series.items()}
        pair["iou"] = [interval(column) for column in (by_class[:, a] - by_class[:, b]).T]
        pair["added"] = interval(w @ (alarm[:, a] & ~alarm[:, b]).sum(1))
        pair["withdrawn"] = interval(w @ (alarm[:, b] & ~alarm[:, a]).sum(1))
        pair["edits"] = {key: interval(values) for key, values in zip(FIELDS, edits[:, j].T, strict=True)}
        require(pair["alarms"][0] == pair["added"][0] - pair["withdrawn"][0], "Alarm mismatch")
        pairs[new + "-" + old] = pair
    order = [INDEX[name] for name in factorial.ARMS[:8]]
    support = factorial.eligibility(w, data["areas"][:, order], truth, recall[:, order])
    for label, item in support.items():
        if "low_pp" in item:
            require(abs(item["low_pp"][0] + item["high_pp"][0] - pairs[label]["recall"][0]) < 1e-9,
                    "Support decomposition")
    totals = pooled(w, data["coverage"])
    ratios = dict(possible=100 * totals[:, :, 1] / totals[:, :, 0].clip(1),
                  full_edit=100 * totals[:, :, 3] / totals[:, :, 2].clip(1))
    coverage = {policy: {name: interval(x[:, i]) for name, x in ratios.items()} for i, policy in enumerate(POLICIES)}
    coverage["active-uniform"] = {name: interval(x[:, 0] - x[:, 1]) for name, x in ratios.items()}
    by_region = regions[:, 0].sum(-1)
    prevalence = dict(images=(counts > 0).sum(0).tolist(), pixels=counts.sum(0).tolist(),
                      region_images=(by_region > 0).sum(0).tolist(), region_pixels=by_region.sum(0).tolist(),
                      draws_no_gt=((w[1:] @ (counts > 0)) == 0).sum(0).tolist())
    return dict(images=len(full), valid=int(counts.sum()), positive=int(positive.sum()), negative=int((~positive).sum()),
                positives_per_class=positive.sum(0).tolist(), prevalence=prevalence, arms=stats, pairs=pairs,
                effects=effects(series), support=support, coverage=coverage,
                sensitivity=sensitivity(full, w, recall, positive))


def run(stage, workers):
    data = ledger(stage, workers)
    report = summarize(data)
    report.update(counts=digest(COUNTS), code=digest(Path(__file__)), lock=digest(prediction.LOCK),
                  protocol=digest(prediction.SPEC), intake=digest(intake.REPORT), classes=data["classes"].tolist(),
                  statistics=dict(draws=10000, seed=1234, unit="image paired, site groups unresolved",
                      interval="Point and pointwise 95% bootstrap percentiles. Descriptive image sensitivity only.",
                      scale="IoU, recall and coverage are percents, changes in percentage points. Other totals are counts.",
                      pairs="New minus old. Edits count changes on the canonical grid and native valid pixels.",
                      effects="I1 text, I2 sparse, I3 circular. On minus off, averaged over other factors. "
                              "Interactions are iterated differences. Only the eight matched 12-window arms enter.",
                      metrics="Pool native 13-class confusion before IoU. Zero for empty union. Query statistics "
                              "use the first 11 classes. Recall averages over positive image-class queries including "
                              "zero recall. Absent alarm at >=16 valid predicted pixels. fp_absent includes smaller areas.",
                      prevalence="13 classes, region order interior then seam. draws_no_gt counts replicates missing "
                                 "all positive images for that class.",
                      sensitivity="Merged mIoU pools pole and traffic light on both axes, then averages 12 classes. "
                                  "Leave-one ranges omit one image at a time and are not intervals of confidence."))
    if stage in ("score", "summarize"):
        write(REPORT, report)
    require(factorial.oof.compare(report, read(REPORT)), "R52 paired replay drift")
    print("PASS R52", stage, "active-uniform recall", report["pairs"]["active-uniform"]["recall"],
          "111-000 mIoU", report["pairs"]["111-000"]["miou"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score", "verify", "recount", "summarize"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.stage, args.workers)
