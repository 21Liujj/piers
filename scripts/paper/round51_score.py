"""R51 matched memory, scan and post-processing diagnostics on locked R44/R49 images."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

import round47_cvrg as intake
import round51_predict as pred
from round9_verify import draws, interval, weights
from round11_active import ROOT, digest, read, require
from round16_labels import jobs
from round20_i1_wild import compare
from round35_calibration import truth
from round50_score import ROWS, COLS, EDITS, MODES, cvrg_truth

COUNTS = pred.PUBLIC / "paired.npz"
REPORT = pred.PUBLIC / "metrics.json"
REFERENCE = ROOT / "results/round50/i2/paired.npz"
REF_SHA = "53d815f0ed5b26928886461e96cddbd717b96350006383203ebc54725e9d65cb"
PARTS = ("dense", "cvrg")
ANCHORS = ["ca128", "all4096", "top128", "grid128", "tile128"]
FACTORS = ["layout", "entropy", "reserve"]
CELLS = ["mixRand", "mixRandP", "mixEnt", "mixEntP", "tileRand", "tileRandP", "tile128", "tileEntP"]
SCAN = ["reverse", "shift", "shiftRev"]
ARMS = list(pred.ARMS)
INDEX = {name: index for index, name in enumerate(ARMS)}
SIGNS = np.array(list(product((-1, 1), repeat=3)))
# Toggling each factor from -1 to +1 holding the other two fixed gives 12 simple contrasts.
EDGES = [(CELLS[j | bit], CELLS[j]) for bit in (4, 2, 1) for j in range(8) if not j & bit]
PAIRS = list(dict.fromkeys(EDGES + [(a, "ca128") for a in ARMS if a != "ca128"] +
                           [(a, "all4096") for a in ARMS if a not in SCAN and a != "all4096"] +
                           [("tile128", "matched"), ("guard", "tile128"),
                            ("shiftRev", "shift"), ("shiftRev", "reverse")]))
EXPOSURE = 100000


def metadata():
    pred.verify()
    rows = read(pred.SPEC)["inputs"]
    keys, parts = [row["key"] for row in rows], [row["part"] for row in rows]
    require(keys == list(read(pred.LOCK)["records"]) and len(set(keys)) == len(keys) == 176, "Input drift")
    require(ARMS == ANCHORS[:4] + CELLS + ["matched"] + SCAN + ["guard"] and len(EDGES) == 12,
            "Design drift")
    intake.validate(read(intake.REPORT))
    require(digest(REFERENCE) == REF_SHA, "R50 counts changed")
    with np.load(REFERENCE, allow_pickle=False) as old:
        idx = [old["ids"].tolist().index(key) for key in keys]
        require(old["part"][idx].tolist() == parts and old["regions_order"].tolist() == ["interior", "seam"]
                and old["modes"].tolist() == MODES, "Mismatched cohorts")
        hashes = old["gt_sha"][idx].tolist()
        classes = old["classes"].tolist()
    return dict(ids=keys, part=parts, gt_sha=hashes, arms=ARMS, modes=MODES, classes=classes,
                regions_order=["interior", "seam"], pairs=PAIRS, edit_columns=EDITS, lock=digest(pred.LOCK),
                protocol=digest(pred.SPEC), code=digest(Path(__file__)), reference=REF_SHA,
                scoring_reference=digest(Path(__file__).with_name("round50_score.py")), intake=digest(intake.REPORT))


def collect(task):
    key, part, hashes, label_source = task
    with np.load(pred.OUT / (Path(key).stem + ".npz"), allow_pickle=False) as archive:
        masks = archive["pred"]
    require(masks.shape == (len(ARMS), 2, 400, 2048) and masks.dtype == np.uint8 and masks.max() < 13,
            "Mask format: " + key)
    require([[sha256(mask.tobytes()).hexdigest() for mask in arm] for arm in masks] == hashes,
            "Prediction changed: " + key)
    target = truth(label_source) if part == "dense" else cvrg_truth(*label_source)
    h, w = target.shape
    require((w, h) == ((2048, 400) if part == "dense" else (1664, 832)), "Label shape")
    valid = target < 13
    labels = target[valid]
    # Combine seam and interior confusion matrices without resizing annotations.
    region = np.zeros(w, dtype=np.int32)
    region[:w // 16] = region[-(w // 16):] = 169
    offset = (13 * target.astype(np.int32) + region)[valid]
    areas = np.empty((len(ARMS), 2, 13), dtype=np.int64)
    regions = np.empty((len(ARMS), 2, 2, 13, 13), dtype=np.int64)
    edits = np.empty((len(PAIRS), 2, len(EDITS)), dtype=np.int64)
    for mode in range(2):
        native = {}
        for index, arm in enumerate(ARMS):
            mask = masks[index, mode]
            areas[index, mode] = np.bincount(mask.ravel(), minlength=13)
            if mode and arm != "guard":
                delta = mask != masks[index, 0]
                require(np.all(areas[index, 0, mask[delta]] >= 16), "Text support veto broken")
            projected = mask if part == "dense" else mask[np.ix_(ROWS, COLS)]
            native[arm] = projected[valid]
            regions[index, mode] = np.bincount(offset + native[arm], minlength=338).reshape(2, 13, 13)
        correct = {name: values == labels for name, values in native.items()}
        for j, (new, old) in enumerate(PAIRS):
            changed = np.count_nonzero(native[new] != native[old])
            won = np.count_nonzero(correct[new] & ~correct[old])
            harmed = np.count_nonzero(correct[old] & ~correct[new])
            edits[j, mode] = changed, won, harmed, changed - won - harmed
    return regions, areas, edits


def validate(data, meta):
    require(all(np.array_equal(data[k], v) for k, v in meta.items()), "Metadata changed")
    shapes = dict(regions=(176, len(ARMS), 2, 2, 13, 13), areas=(176, len(ARMS), 2, 13),
                  edits=(176, len(PAIRS), 2, len(EDITS)))
    for name, shape in shapes.items():
        a = data[name]
        require(a.shape == shape and a.dtype == np.int64 and a.min() >= 0, "Invalid count array " + name)
    hist, areas, edits = (data[name] for name in shapes)
    support = hist.sum(-1)
    require(np.all(support == support[:, :1, :1]) and np.all(areas.sum(-1) == 400 * 2048),
            "Support mismatch")
    correct = hist.trace(axis1=-2, axis2=-1).sum(-1)
    require(np.array_equal(edits[..., 0], edits[..., 1:].sum(-1)) and
            np.all(edits[..., 0] <= support[:, 0, 0].sum((1, 2))[:, None, None]), "Invalid edit counts")
    for j, (new, old) in enumerate(PAIRS):
        require(np.array_equal(correct[:, INDEX[new]] - correct[:, INDEX[old]],
                               edits[:, j, :, 1] - edits[:, j, :, 2]), "Net correct mismatch")
    single = [INDEX[arm] for arm in ARMS if arm != "guard"]
    base, text = areas[:, single, 0], areas[:, single, 1]
    hits = hist.sum(3).diagonal(axis1=-2, axis2=-1)
    low = base < 16
    require(np.all(text[low] <= base[low]) and np.all(hits[:, single, 1][low] <= hits[:, single, 0][low]),
            "Low-support text gain")
    with np.load(REFERENCE, allow_pickle=False) as ref:
        indices = [ref["ids"].tolist().index(key) for key in meta["ids"]]
        original = [ref["arms"].tolist().index(arm) for arm in ANCHORS]
        current = [INDEX[arm] for arm in ANCHORS]
        for field in ("regions", "areas"):
            require(np.array_equal(data[field][:, current], ref[field][indices][:, original]),
                    "R50 anchor drift " + field)


def ledger(stage, workers, folder):
    meta = metadata()
    if stage in ("score", "recount"):
        require(stage != "score" or not COUNTS.exists() and not REPORT.exists(), "Existing results")
        dense, _ = jobs(ROOT / "results/round16/visual", ROOT.parent / "data")
        sources = {row[0]: row for row in dense if row[5] == 400}
        palette = intake.palette(folder, read(intake.DESIGN))
        for row in read(intake.REPORT)["records"]:
            sources["cvrg/" + row["name"]] = (folder / "all-rgb-masks" / row["name"],
                                               row["sha256"]["all-rgb-masks"], palette)
        require(all(sources[key][4 if part == "dense" else 1] == expected
                    for key, part, expected in zip(meta["ids"], meta["part"], meta["gt_sha"], strict=True)),
                "Annotation digest mismatch")
        frozen = read(pred.LOCK)["records"]
        tasks = [(key, part, frozen[key]["sha"], sources[key])
                 for key, part in zip(meta["ids"], meta["part"], strict=True)]
        with ProcessPoolExecutor(workers) as pool:
            regions, areas, edits = [np.stack(values) for values in zip(*pool.map(collect, tasks), strict=True)]
        counted = dict(regions=regions, areas=areas, edits=edits, **meta)
        validate(counted, meta)
        if stage == "score":
            with COUNTS.open("xb") as output:
                np.savez_compressed(output, **counted)
    with np.load(COUNTS, allow_pickle=False) as archive:
        data = dict(archive)
    validate(data, meta)
    if stage == "recount":
        require(all(np.array_equal(data[k], a) for k, a in counted.items()), "Native recount drift")
    return data


def by_class(w, hist):
    hits = hist.diagonal(axis1=-2, axis2=-1)
    union = hist.sum(-2) + hist.sum(-1) - hits

    def pool(array):
        return (w @ array.reshape(len(hist), -1)).reshape(len(w), len(ARMS), 13)

    return 100 * pool(hits) / pool(union).clip(1)


def series(regions, w):
    hist = regions.sum(2)
    gt = hist[:, 0].sum(-1)[:, :11]
    predicted = hist.sum(-2)[:, :, :11]
    hits = hist.diagonal(axis1=-2, axis2=-1)
    absent = gt == 0
    false_area = predicted * absent[:, None]
    alarms = false_area >= 16
    positive = w @ (~absent).sum(1)
    negative = w @ absent.sum(1)
    require(np.all(positive > 0) and np.all(negative > 0), "Invalid query denominators")
    valid = w @ hist[:, 0].sum((1, 2))
    recall = hits[..., :11] / gt[:, None].clip(1)
    iou = by_class(w, hist)
    values = dict(miou=iou.mean(-1), seam=by_class(w, regions[:, :, 1]).mean(-1),
                  interior=by_class(w, regions[:, :, 0]).mean(-1),
                  recall=100 * (w @ recall.sum(-1)) / positive[:, None],
                  correct=w @ hits.sum(-1), large_correct=w @ (hits[..., :11] * (gt[:, None] >= EXPOSURE)).sum(-1),
                  fp=w @ (predicted - hits[..., :11]).sum(-1), alarms=w @ alarms.sum(-1),
                  fp_absent=w @ false_area.sum(-1))
    values["seam_minus_interior"] = values["seam"] - values["interior"]
    values["alarm_pct"] = 100 * values["alarms"] / negative[:, None]
    values["fp_absent_pct"] = 100 * values["fp_absent"] / valid[:, None]
    return values, iou, alarms, hist, false_area


def coefficients():
    # Difference averaged over the remaining factors, never a sum of conditional contrasts.
    matrix = {}
    for order in (1, 2, 3):
        for axes in combinations(range(3), order):
            key = ":".join(FACTORS[axis] for axis in axes)
            matrix[key] = np.prod(SIGNS[:, axes], axis=1) / 2 ** (3 - order)
    basis = np.stack(list(matrix.values()))
    require(np.linalg.matrix_rank(basis) == 7 and not basis.sum(1).any(), "Aliased effects")
    return matrix


def effects(values):
    result = {}
    coef = coefficients()
    for metric, samples in values.items():
        y = samples[:, [INDEX[a] for a in CELLS]]
        diff = {key: y @ c for key, c in coef.items()}
        for axis, factor in enumerate(FACTORS):
            edge = EDGES[4 * axis:4 * (axis + 1)]
            independent = np.mean([samples[:, INDEX[a]] - samples[:, INDEX[b]] for a, b in edge], axis=0)
            require(np.allclose(diff[factor], independent, atol=1e-9, rtol=0), "Factor direction")
        diagonal = sum(diff[f] for f in FACTORS) + diff[":".join(FACTORS)] / 4
        require(np.allclose(y[:, 7] - y[:, 0], diagonal, atol=1e-9, rtol=0), "Cube contrast")
        result[metric] = {k: interval(v) for k, v in diff.items()}
    return result


def contrasts(values):
    return {a + "-" + b: {metric: interval(x[:, INDEX[a]] - x[:, INDEX[b]]) for metric, x in values.items()}
            for a, b in PAIRS}


def summarize(regions, edits, w):
    values, iou, alarms, hist, absent_area = series(regions, w)
    support = hist[:, 0].sum(-1)
    hits = hist.sum(0).diagonal(axis1=-2, axis2=-1)
    false = hist.sum((0, 2)) - hits
    arms = {}
    for arm, i in INDEX.items():
        arms[arm] = {name: interval(x[:, i]) for name, x in values.items()}
        arms[arm].update(iou=iou[0, i].tolist(), tp=hits[i].tolist(), fp13=false[i].tolist(),
                         absent_by_class=absent_area[:, i].sum(0).tolist())
    pairs = contrasts(values)
    absent = support[:, :11] == 0
    for j, (new, old) in enumerate(PAIRS):
        a, b = INDEX[new], INDEX[old]
        pair = pairs[new + "-" + old]
        added = alarms[:, a] & ~alarms[:, b]
        withdrawn = alarms[:, b] & ~alarms[:, a]
        pair["added"] = interval(w @ added.sum(1))
        pair["withdrawn"] = interval(w @ withdrawn.sum(1))
        require(pair["alarms"][0] == pair["added"][0] - pair["withdrawn"][0], "Alarm mismatch")
        for k, label in enumerate(EDITS):
            pair[label] = interval(w @ edits[:, j, k])
        # False area counts all absent classes, including those below the alert threshold.
        delta = absent_area[:, a] - absent_area[:, b]
        states = dict(added=added, withdrawn=withdrawn, persistent=alarms[:, a] & alarms[:, b],
                      subthreshold=absent & ~alarms[:, a] & ~alarms[:, b])
        require(np.array_equal(sum(z.astype(int) for z in states.values()), absent), "Alarm partition")
        pair["absent_area_by_state"] = {name: interval(w @ (delta * mask).sum(1))
                                        for name, mask in states.items()}
        require(sum(v[0] for v in pair["absent_area_by_state"].values()) == pair["fp_absent"][0],
                "False area decomposition")
        pair["iou"] = [interval(v) for v in (iou[:, a] - iou[:, b]).T]
    return dict(images=len(hist), valid=int(support.sum()), positive=int((~absent).sum()),
                negative=int(absent.sum()), large_queries=int((support[:, :11] >= EXPOSURE).sum()),
                support=support.sum(0).tolist(), arms=arms, pairs=pairs, effects=effects(values)), values


def report(data):
    result = dict(counts=digest(COUNTS), code=digest(Path(__file__)), protocol=digest(pred.SPEC),
                  lock=digest(pred.LOCK), classes=data["classes"].tolist(), domain_gap={},
                  statistics=dict(draws=10000, seed=1234, unit="image paired within dataset",
                      interval="Point and 2.5th/97.5th bootstrap percentiles. Exploratory, unadjusted.",
                      scale="IoU, recall and *_pct are percents, changes in percentage points. Other totals are counts.",
                      pairs="New minus old. Correct, won and harmed count native valid pixels across 13 classes. "
                            "Large_correct counts first-11 hits only on image-class GT supports >=100000 pixels.",
                      risk="fp and alarms use the first 11 classes. Alarm if GT absent and valid predictions >=16. "
                           "fp_absent includes subthreshold pixels. alarm_pct divides by number of absent queries, "
                           "fp_absent_pct by all valid pixels.",
                      effects="layout=tile-mix, entropy=Ent-Rand, reserve=P-noP. Differences and higher-order "
                              "differences averaged over the remaining factors. tile128 denotes tileEnt without P.",
                      domain_gap="CVRG effect minus DensePASS effect, rates only. Independent successive draws "
                                 "from one RNG seeded at 1234. Separate R9 draws within domain."))
    for mode, label in enumerate(MODES):
        rng = np.random.default_rng(1234)
        independent = {}
        for part in PARTS:
            subset = data["part"] == part
            regions, edits = data["regions"][subset, :, mode], data["edits"][subset, :, mode]
            w = weights(len(regions))
            stats, values = summarize(regions, edits, w)
            result.setdefault(part, {})[label] = stats
            sample = draws(len(regions), rng)
            independent[part] = values if np.array_equal(w, sample) else series(regions, sample)[0]
        gap = {name: independent["cvrg"][name] - independent["dense"][name]
               for name in ("miou", "recall", "seam", "interior", "seam_minus_interior", "alarm_pct", "fp_absent_pct")}
        result["domain_gap"][label] = dict(pairs=contrasts(gap), effects=effects(gap))
    return result


def run(stage, workers, folder):
    data = ledger(stage, workers, folder)
    output = report(data)
    if stage in ("score", "summarize"):
        with REPORT.open("x", encoding="utf-8") as stream:
            json.dump(output, stream, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
    require(compare(output, read(REPORT)), "I2 paired summary drift")
    for part in (*PARTS, "domain_gap"):
        print("PASS", stage, part, "layout mIoU pp", output[part]["raw"]["effects"]["miou"]["layout"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score", "verify", "recount", "summarize"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cvrg", type=Path, default=ROOT.parent / "data_extra/CVRG-Pano")
    args = parser.parse_args()
    run(args.stage, args.workers, args.cvrg)
