"""Paired native evaluation and offline replay for the jointly locked CVRG-Pano R48/R49 arms."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

import round44_score as factorial
import round45_demand as demand
import round45_score as acquisition
import round47_cvrg as intake
import round48_49_infer as infer
import round48_49_predict as prediction
from round9_verify import interval, weights
from round11_active import ROOT, digest, read, require
from round44_score import iou, pooled
from round45_demand import fingerprint, save

PUBLIC = ROOT / "results/round48_49/cvrg"
OUT = ROOT / "runs/round48_49/cvrg"
SPEC = PUBLIC / "protocol.json"
LOCK = PUBLIC / "predictions.json"
COUNTS = PUBLIC / "paired.npz"
REPORT = PUBLIC / "metrics.json"

# Names within each prior analysis are aliases. Do not mix the two sets of shifted words.
R48 = {name: {"raw": "011", "full": "111"}.get(name, name) for name in [*acquisition.ARMS, "robust"]}
R49 = {name: ("full_half" if name == "half_turn" else "full_" + name if name.startswith("shift_") else name)
       for name in factorial.ARMS}
BLOCKS = infer.GROUPS
ARMS = sum(BLOCKS.values(), [])
SHIFTS = infer.SHIFTS
POLICIES = demand.POLICIES
PAIRS48 = [*acquisition.PAIRS, ("low", "raw"), ("robust", "active"), ("robust", "active_spread"),
           ("robust", "raw"), ("robust", "full"), ("robust", "uniform")]
PAIRS = list(dict.fromkeys(
    [*factorial.PAIRS, ("D18T", "D18"), ("111", "full_half"),
     *((R48[new], R48[old]) for new, old in PAIRS48 if old != "word_median"),
     *((arm, "011") for arm in R48.values() if arm != "011")]))
FIELDS = ["canonical", "valid", "won", "harmed", "wrong_to_wrong"]
W, H = 1664, 832
# Native pixel centres projected into canonical cells. No resizing of labels.
X = (2 * np.arange(W) + 1) * 2048 // (2 * W)
Y = (2 * np.arange(H) + 1) * 400 // (2 * H)
SEAM = (np.arange(W) < 104) | (np.arange(W) >= W - 104)


def metadata():
    require(np.array_equal(X, infer.COLS) and np.array_equal(Y, infer.ROWS), "Native projection drift")
    prediction.verify()
    audit = read(intake.REPORT)
    intake.validate(audit)
    require(not audit["unknown_rgb"] and not audit["coarse_mismatches"] and len(audit["records"]) == 76,
            "Invalid R47 intake")
    ids = ["cvrg/" + row["name"] for row in audit["records"]]
    records = read(LOCK)["records"]
    require(ids == list(records) and len(set(ids)) == 76, "Unpaired CVRG identities")
    require(len(ARMS) == len(set(ARMS)) == 38 and set(ARMS) == set(R48.values()) | set(R49.values()),
            "Arm definition drift")
    meta = dict(ids=ids, arms=ARMS, pairs=PAIRS, edit_columns=FIELDS, regions_order=["interior", "seam"],
                policies=POLICIES, coverage_columns=["possible", "selected_possible", "full_changes",
                                                    "selected_changes", "cells_shared_active"],
                classes=read(intake.TASKS)["densepass13"]["classes"],
                gt_sha=[r["sha256"]["all-rgb-masks"] for r in audit["records"]],
                lock=digest(LOCK), protocol=digest(SPEC), intake=digest(intake.REPORT), code=digest(Path(__file__)))
    return meta, audit["records"], records


def masks_for(name, record):
    masks = {}
    for block, arms in BLOCKS.items():
        with np.load(OUT / block / Path(name).with_suffix(".npz"), allow_pickle=False) as archive:
            for arm in arms:
                mask = archive[arm]
                require(fingerprint(mask) == record["sha"][arm], "Prediction drift: " + name + "/" + arm)
                masks[arm] = mask
    # A vetoed class may lose pixels, but cannot gain any, including ignored native positions.
    areas = {arm: np.bincount(mask.ravel(), minlength=13) for arm, mask in masks.items()}
    for arm, mask in masks.items():
        base = {"100": "000", "101": "001", "110": "010", "D18T": "D18"}.get(arm, "011")
        if arm not in ("000", "001", "010", "011", "D18"):
            changed = mask != masks[base]
            require(np.all(areas[base][mask[changed]] >= 16), "Unsupported recipient: " + arm)
    return masks, np.stack([areas[arm] for arm in ARMS])


def coverage(masks, record):
    roi = {name: demand.write_mask(np.asarray(record["columns"][name])) for name in POLICIES}
    possible = np.asarray(record["counts"])
    raw, full = masks["011"], masks["111"]
    changed = full != raw
    results = []
    for policy, selected in roi.items():
        cells = selected[::80, ::64]
        require(not np.any((masks[policy] != raw) & ~selected), "Sparse write leak")
        if policy != "low":
            require(np.array_equal(masks[policy], np.where(selected, masks[policy + "_spread"], raw)),
                    "Different sparse evidence")
        results.append([possible.sum(), possible[cells].sum(), changed.sum(), (changed & selected).sum(),
                        (cells & roi["active"][::80, ::64]).sum()])
    require(np.array_equal(masks["full_active"], np.where(roi["active"], full, raw)), "Full write mask")
    for shift in SHIFTS:
        require(not np.any((masks[shift] != raw) & ~roi["active"]), "Shift write leak")
    robust = masks["robust"]
    require(np.all((robust == masks["active"]) | (robust == masks["active_spread"]))
            and np.count_nonzero(robust != masks["active"]) == record["robust"]
            and np.count_nonzero(masks["active_spread"] != masks["active"]) == record["proposals"],
            "Propagation drift")
    return np.asarray(results, dtype=np.int64)


def collect(task):
    row, record, folder, lookup = task
    masks, areas = masks_for(row["name"], record)
    covered = coverage(masks, record)
    path = folder / "all-rgb-masks" / row["name"]
    require(digest(path) == row["sha256"]["all-rgb-masks"], "Native mask drift")
    with Image.open(path) as image:
        require(image.mode == "RGB" and image.size == (W, H), "Native mask format")
        rgb = np.asarray(image, dtype=np.uint32)
        packed = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    codes, index = np.unique(packed.ravel(), return_inverse=True)
    require(set(codes.tolist()) <= lookup.keys(), "Unknown mask colour")
    truth = np.asarray([lookup[code][1] for code in codes], dtype=np.uint8)[index].reshape(H, W)
    valid = truth < 13
    labels = truth[valid]
    # Interior and seam are disjoint on the native grid. Histograms use true rows.
    offset = (truth.astype(np.int32) * 13 + 169 * SEAM)[valid]
    native, regions = {}, []
    for arm in ARMS:
        projected = masks[arm][np.ix_(Y, X)]
        require(sha256(projected.tobytes()).hexdigest() == record["native"][arm], "Native drift: " + arm)
        pred = projected[valid]
        native[arm] = pred
        regions.append(np.bincount(offset + pred, minlength=338).reshape(2, 13, 13))
    edits = []
    for new, old in PAIRS:
        different = native[new] != native[old]
        won = (different & (native[new] == labels)).sum()
        harmed = (different & (native[old] == labels)).sum()
        changed = different.sum()
        edits.append([(masks[new] != masks[old]).sum(), changed, won, harmed, changed - won - harmed])
    return np.stack(regions).astype(np.int64), areas.astype(np.int64), np.asarray(edits, dtype=np.int64), covered


def validate(data, meta, rows):
    require(all(np.array_equal(data[k], value) for k, value in meta.items()), "Metadata drift")
    shapes = dict(regions=(76, len(ARMS), 2, 13, 13), areas=(76, len(ARMS), 13),
                  edits=(76, len(PAIRS), len(FIELDS)), coverage=(76, 3, 5))
    for key, shape in shapes.items():
        require(data[key].shape == shape and data[key].dtype == np.int64 and data[key].min() >= 0,
                "Count format: " + key)
    regions, areas, edits, covered = (data[key] for key in shapes)
    support = regions.sum(-1)
    masses = np.asarray([[row["pixel_counts"].get(str(c), 0) for c in range(13)] for row in rows])
    require(np.all(support == support[:, :1]) and np.array_equal(support[:, 0].sum(1), masses)
            and np.all(support[:, 0].sum(-1) <= H * np.array([W - 208, 208]))
            and np.all(areas.sum(-1) == 400 * 2048), "Native/canonical support drift")
    hits = regions.sum(2).diagonal(axis1=-2, axis2=-1)
    correct = hits.sum(-1)
    for j, (new, old) in enumerate(PAIRS):
        after, before = ARMS.index(new), ARMS.index(old)
        part = edits[:, j]
        require(np.array_equal(correct[:, after] - correct[:, before], part[:, 2] - part[:, 3])
                and np.array_equal(part[:, 1], part[:, 2:].sum(1))
                and np.all(part[:, 1] <= masses.sum(1)) and np.all(part[:, 0] <= 400 * 2048), "Edit mismatch")
        if (new, old) in factorial.PAIRS[:4] or old == "011" and new in R48.values() or new == "D18T":
            low = areas[:, before] < 16
            require(np.all(areas[:, after][low] <= areas[:, before][low])
                    and np.all(hits[:, after][low] <= hits[:, before][low]), "Support veto drift")
    require(np.all(covered[:, 0, 1] >= covered[:, 1, 1]) and np.all(covered[:, 1, 1] >= covered[:, 2, 1])
            and np.all(covered[:, :, 1] <= covered[:, :, 0]) and np.all(covered[:, :, 3] <= covered[:, :, 2])
            and np.all(covered[:, :, 4] <= 40) and np.all(covered[:, 0, 4] == 40)
            and np.array_equal(covered[:, 0, 3], edits[:, PAIRS.index(("full_active", "011")), 0])
            and np.all(covered[:, :, 2] == edits[:, PAIRS.index(("111", "011")), 0, None]), "Coverage drift")
    for i, name in enumerate(POLICIES):
        require(np.all(edits[:, PAIRS.index((name, "011")), 0] <= covered[:, i, 1]), "Bound violation")
    accepted = edits[:, PAIRS.index(("robust", "active"))]
    rejected = edits[:, PAIRS.index(("robust", "active_spread"))]
    require(np.array_equal(accepted + rejected[:, [0, 1, 3, 2, 4]], edits[:, PAIRS.index(("active_spread", "active"))]),
            "Selective propagation accounting")


def ledger(stage, workers, folder):
    meta, rows, records = metadata()
    if stage in ("score", "recount"):
        if stage == "score":
            require(not COUNTS.exists() and not REPORT.exists(), "Existing counts or results. Use verify or recount.")
        lookup = intake.palette(folder, read(intake.DESIGN))
        tasks = [(row, records[key], folder, lookup) for row, key in zip(rows, meta["ids"], strict=True)]
        with ProcessPoolExecutor(workers) as pool:
            regions, areas, edits, covered = [np.stack(values) for values in zip(*pool.map(collect, tasks), strict=True)]
        counts = dict(regions=regions, areas=areas, edits=edits, coverage=covered, **meta)
        validate(counts, meta, rows)
        if stage == "score":
            with COUNTS.open("xb") as stream:
                np.savez_compressed(stream, **counts)
    with np.load(COUNTS, allow_pickle=False) as archive:
        data = dict(archive)
    validate(data, meta, rows)
    if stage == "recount":
        require(all(np.array_equal(data[key], value) for key, value in counts.items()), "Native recount drift")
    return data


def transfer(data):
    indices = [ARMS.index(name) for name in R48.values()]
    regions = data["regions"][:, indices]
    areas = data["areas"][:, ARMS.index("011")]
    draws = weights(len(regions))
    full = regions.sum(2)
    truth = full[:, 0].sum(-1)[:, :11]
    positive = truth > 0
    denominator = draws @ positive.sum(1)
    hits = full.diagonal(axis1=-2, axis2=-1)
    predicted = full.sum(-2)[:, :, :11]
    alarms = (predicted >= 16) & ~positive[:, None]
    recall = hits[:, :, :11] / truth[:, None].clip(1)
    low = (areas[:, :11] < 16) & positive
    delta = recall - recall[:, :1]
    per_class = iou(draws, full)
    values = dict(miou=per_class.mean(2), seam=iou(draws, regions[:, :, 1]).mean(2),
                  interior=iou(draws, regions[:, :, 0]).mean(2),
                  recall=100 * pooled(draws, recall.sum(2)) / denominator[:, None],
                  low_pp=100 * pooled(draws, (delta * low[:, None]).sum(2)) / denominator[:, None],
                  high_pp=100 * pooled(draws, (delta * ~low[:, None]).sum(2)) / denominator[:, None],
                  correct=pooled(draws, hits.sum(2)), fp=pooled(draws, (predicted - hits[:, :, :11]).sum(2)),
                  alarms=pooled(draws, alarms.sum(2)),
                  added_vs_raw=pooled(draws, (alarms & ~alarms[:, :1]).sum(2)),
                  withdrawn_vs_raw=pooled(draws, (~alarms & alarms[:, :1]).sum(2)))
    require(np.allclose(values["recall"] - values["recall"][:, :1], values["low_pp"] + values["high_pp"],
                        atol=1e-9, rtol=0), "Recall split")
    edits = pooled(draws, data["edits"])
    raw_edits = np.stack([np.zeros_like(edits[:, 0]) if arm == "011" else edits[:, PAIRS.index((arm, "011"))]
                          for arm in R48.values()], axis=1)
    for k, name in enumerate(FIELDS):
        values["valid_edits" if name == "valid" else name] = raw_edits[:, :, k]
    index = {name: i for i, name in enumerate(R48)}
    shifts = [index[name] for name in SHIFTS]
    series = {name: dict(zip(R48, matrix.T, strict=True)) for name, matrix in values.items()}
    # A median of per-draw statistics is a reference, never a mask or an alarm event set.
    for name, matrix in values.items():
        series[name]["word_median"] = np.median(matrix[:, shifts], axis=1)
    arms = {arm: {name: interval(results[arm]) for name, results in series.items()} for arm in (*R48, "word_median")}
    for arm, i in index.items():
        arms[arm]["iou"] = per_class[0, i].tolist()
        arms[arm]["query_recall"] = (100 * recall[:, i].sum(0) / positive.sum(0).clip(1)).tolist()
        arms[arm]["net_vs_raw"] = interval(values["correct"][:, i] - values["correct"][:, 0])
    differences = {}
    for new, old in PAIRS48:
        result = {name: interval(results[new] - results[old]) for name, results in series.items()}
        if old != "word_median":
            before, after = alarms[:, index[old]], alarms[:, index[new]]
            result["added"] = interval(draws @ (after & ~before).sum(1))
            result["withdrawn"] = interval(draws @ (before & ~after).sum(1))
            result["iou"] = [interval(col) for col in (per_class[:, index[new]] - per_class[:, index[old]]).T]
            change = edits[:, PAIRS.index((R48[new], R48[old]))]
            result["edits"] = {key: interval(col) for key, col in zip(FIELDS, change.T, strict=True)}
            require(result["added"][0] - result["withdrawn"][0] == result["alarms"][0], "Alarm mismatch")
        differences[new + "-" + old] = result
    totals = pooled(draws, data["coverage"])
    ratios = dict(possible=100 * totals[:, :, 1] / totals[:, :, 0].clip(1),
                  full_edit=100 * totals[:, :, 3] / totals[:, :, 2].clip(1),
                  overlap_active=100 * totals[:, :, 4] / (40 * len(regions)))
    measured = {policy: {name: interval(values[:, i]) for name, values in ratios.items()}
                for i, policy in enumerate(POLICIES)}
    measured["active-uniform"] = {name: interval(values[:, 0] - values[:, 1]) for name, values in ratios.items()}
    recall_pass = {old: differences["active-" + old]["recall"][1] > 0 for old in ("uniform", "low", "raw", "word_median")}
    raw_delta = differences["active-raw"]
    screens = dict(primary=recall_pass["uniform"], recall=recall_pass, nonnegative_miou=raw_delta["miou"][0] >= 0,
                   no_new_alarm=raw_delta["added"][0] == 0)
    screens["quality_only"] = all(recall_pass.values()) and screens["nonnegative_miou"] and screens["no_new_alarm"]
    return dict(images=len(regions), valid=int(full[:, 0].sum()), positive=int(positive.sum()), negative=int((~positive).sum()),
                low_positive=int(low.sum()), positives_by_class=positive.sum(0).tolist(), arms=arms, pairs=differences,
                coverage=measured, screens=screens)


def joint(data):
    indices = [ARMS.index(name) for name in R49.values()]
    changes = [PAIRS.index(pair) for pair in factorial.PAIRS]
    result = factorial.summarize(("cvrg", "online", data["regions"][:, indices], data["areas"][:, indices],
                                  data["edits"][:, changes, :4]))
    result["screens"]["primary"] = result["screens"]["matched_improvement"]
    return result


def run(stage, workers, folder):
    data = ledger(stage, workers, folder)
    r48, r49 = transfer(data), joint(data)
    for name in ("images", "valid", "positive", "negative"):
        require(r48[name] == r49[name], "Different scoring populations")
    require((r48["images"], r48["valid"], r48["positive"], r48["negative"]) == (76, 104137404, 625, 211),
            "Intake mismatch")
    for raw, full in (("raw", "011"), ("full", "111")):
        for name in ("miou", "recall", "seam", "interior", "alarms", "correct", "fp"):
            require(np.allclose(r48["arms"][raw][name], r49["arms"][full][name], atol=1e-9, rtol=0),
                    "Cross-round anchor drift")
    report = dict(code=digest(Path(__file__)), counts=digest(COUNTS), lock=digest(LOCK), protocol=digest(SPEC),
                  statistics=dict(draws=10000, seed=1234, unit="paired image, site groups unresolved",
                                  interval="point and pointwise 95% percentile limits, descriptive sensitivity only",
                                  scale="percent or percentage points for IoU/recall, counts for pixels and alarms",
                                  edits="R48 arm entries vs raw. Pair edits are direct changes from old to new.",
                                  cost="Reported separately. Quality-only screens do not test speed."),
                  primary={"r48": "active-uniform/recall", "r49": "111-000/miou"},
                  aliases=dict(r48=R48, r49=R49), r48=r48, r49=r49)
    if stage in ("score", "summarize"):
        save(REPORT, report)
    require(factorial.oof.compare(report, read(REPORT)), "Paired replay drift")
    print("PASS paired CVRG", stage, "R48 active-uniform recall", r48["pairs"]["active-uniform"]["recall"],
          "R49 111-000 mIoU", r49["pairs"]["111-000"]["miou"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score", "verify", "recount", "summarize"),
                        help="score generates counts and metrics, verify replays public counts, recount checks "
                             "private masks, summarize completes a missing report from existing counts")
    parser.add_argument("--data", type=Path, default=ROOT.parent / "data_extra/CVRG-Pano")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.stage, args.workers, args.data)
