"""R50 paired I2 diagnostic. Only score and recount require the original images' annotations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

import round47_cvrg as intake
import round50_predict as pred
from round9_verify import draws, interval, weights
from round11_active import ROOT, digest, read, require
from round16_labels import jobs
from round20_i1_wild import compare
from round35_calibration import truth

COUNTS = pred.PUBLIC / "paired.npz"
REPORT = pred.PUBLIC / "metrics.json"
REFERENCES = {"dense": ROOT / "results/round44/joint_system/paired.npz",
              "cvrg": ROOT / "results/round48_49/cvrg/paired.npz"}
ARMS = list(pred.ARMS)
INDEX = {name: index for index, name in enumerate(ARMS)}
ANCHORS = {"ca128": ("011", "111"), "all4096": ("001", "101")}
MODES = ["raw", "text"]
PAIRS = list(dict.fromkeys([
    ("top128", "ca128"), ("tile128", "top128"), ("grid128", "tile128"),
    ("top512", "top128"), ("tile512", "tile128"), ("tile512", "top512"),
    ("ca512", "ca128"), ("packed128", "ca128"), ("top512", "ca512"),
    *((arm, baseline) for baseline in ANCHORS for arm in ARMS if arm != baseline)]))
EDITS = ["changed", "won", "harmed", "wrong_to_wrong"]
ROWS = ((2 * np.arange(832) + 1) * 400) // 1664
COLS = ((2 * np.arange(1664) + 1) * 2048) // 3328


def metadata():
    pred.verify()
    rows = read(pred.SPEC)["inputs"]
    records = read(pred.LOCK)["records"]
    keys = [row["key"] for row in rows]
    require(set(keys) == set(records) and len(keys) == len(set(keys)) == 176, "Input membership")
    require(len(INDEX) == len(ARMS) == 9 and all(a in INDEX and b in INDEX for a, b in PAIRS),
            "I2 arms or pair names changed")
    intake.validate(read(intake.REPORT))
    parts = [row["part"] for row in rows]
    targets = {}
    for part, filename in REFERENCES.items():
        with np.load(filename, allow_pickle=False) as ref:
            mask = ref["part"] == part if part == "dense" else np.ones(len(ref["ids"]), bool)
            targets.update(zip(ref["ids"][mask].tolist(), ref["gt_sha"][mask].tolist(), strict=True))
            require(set(ref["ids"][mask]) == {r["key"] for r in rows if r["part"] == part},
                    "Wrong cohort: " + part)
    return dict(ids=keys, part=parts, gt_sha=[targets[key] for key in keys], arms=ARMS, modes=MODES,
                classes=read(intake.TASKS)["densepass13"]["classes"], regions_order=["interior", "seam"],
                pairs=PAIRS, edit_columns=EDITS, lock=digest(pred.LOCK), protocol=digest(pred.SPEC),
                code=digest(Path(__file__)), references=[digest(path) for path in REFERENCES.values()],
                intake=digest(intake.REPORT))


def cvrg_truth(path, expected, lookup):
    require(digest(path) == expected, "CVRG label drift")
    with Image.open(path) as image:
        require(image.size == (1664, 832) and image.mode == "RGB", "CVRG labels")
        rgb = np.asarray(image, dtype=np.uint32)
    codes = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    colors, inverse = np.unique(codes.ravel(), return_inverse=True)
    require(set(colors.tolist()) <= lookup.keys(), "Unknown color")
    return np.asarray([lookup[c][1] for c in colors], dtype=np.uint8)[inverse].reshape(codes.shape)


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
            if mode:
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
    for part, filename in REFERENCES.items():
        ids = np.array(meta["ids"])[np.array(meta["part"]) == part]
        with np.load(filename, allow_pickle=False) as ref:
            require(ref["regions_order"].tolist() == meta["regions_order"], "Region order")
            indices = [ref["ids"].tolist().index(key) for key in ids]
            for field, observed in (("regions", hist), ("areas", areas)):
                reference = ref[field][indices]
                if part == "dense":
                    reference = reference[:, ref["versions"].tolist().index("online")]
                group = observed[np.asarray(meta["part"]) == part]
                for arm, names in ANCHORS.items():
                    columns = [ref["arms"].tolist().index(name) for name in names]
                    require(np.array_equal(group[:, INDEX[arm]], reference[:, columns]),
                            f"{part} {arm} {field} differs from frozen R44/R49")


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
    support = hist[:, 0].sum(-1)[:, :11]
    predicted = hist.sum(-2)
    hits = hist.diagonal(axis1=-2, axis2=-1)
    positive = support > 0
    alarms = ~positive[:, None] & (predicted[..., :11] >= 16)
    per_query = hits[..., :11] / support[:, None].clip(1)
    denom = w @ positive.sum(1)
    require(np.all(denom > 0), "No positive queries")
    iou = by_class(w, hist)
    values = dict(miou=iou.mean(-1), seam=by_class(w, regions[:, :, 1]).mean(-1),
                  interior=by_class(w, regions[:, :, 0]).mean(-1),
                  recall=100 * (w @ per_query.sum(-1)) / denom[:, None],
                  correct=w @ hits.sum(-1), fp=w @ (predicted - hits)[..., :11].sum(-1),
                  alarms=w @ alarms.sum(-1))
    return values, iou, alarms, hist


def summarize(regions, edits, w):
    values, iou, alarms, hist = series(regions, w)
    support = hist[:, 0].sum(-1)
    pred_count = hist.sum((0, 2))
    hits = hist.sum(0).diagonal(axis1=-2, axis2=-1)
    false = pred_count - hits
    union = support.sum(0)[None, :] + false
    require(np.all(union > 0), "Class decomposition requires positive pooled unions")
    arms = {}
    for arm, j in INDEX.items():
        arms[arm] = {name: interval(x[:, j]) for name, x in values.items()}
        arms[arm].update(iou=iou[0, j].tolist(), tp=hits[j].tolist(), fp13=false[j].tolist())
    pairs = {}
    for k, (new, old) in enumerate(PAIRS):
        a, b = INDEX[new], INDEX[old]
        pair = {name: interval(x[:, a] - x[:, b]) for name, x in values.items()}
        pair["added"] = interval(w @ (alarms[:, a] & ~alarms[:, b]).sum(-1))
        pair["withdrawn"] = interval(w @ (alarms[:, b] & ~alarms[:, a]).sum(-1))
        require(pair["alarms"][0] == pair["added"][0] - pair["withdrawn"][0], "Alarm mismatch")
        for j, label in enumerate(EDITS):
            pair[label] = interval(w @ edits[:, k, j])
        pair["iou"] = [interval(v) for v in (iou[:, a] - iou[:, b]).T]
        dt, df = hits[a] - hits[b], false[a] - false[b]
        # Rearrangement for fixed GT: U_new * delta_IoU = delta_TP - IoU_old * delta_FP.
        tp_part = 100 * dt / union[a]
        fp_part = -iou[0, b] * df / union[a]
        require(np.allclose(tp_part + fp_part, iou[0, a] - iou[0, b], atol=1e-10, rtol=0),
                "TP/FP identity")
        pair.update(delta_tp=dt.tolist(), delta_fp=df.tolist(), tp_pp=tp_part.tolist(), fp_pp=fp_part.tolist())
        pairs[new + "-" + old] = pair
    pos = support[:, :11] > 0
    return dict(images=len(hist), valid=int(support.sum()), positive=int(pos.sum()), negative=int((~pos).sum()),
                support=support.sum(0).tolist(), arms=arms, pairs=pairs, interaction=interaction(values)), values


def interaction(values):
    # Difference-in-differences: tile advantage at larger minus smaller K.
    return {metric: interval((a[:, INDEX["tile512"]] - a[:, INDEX["top512"]]) -
                             (a[:, INDEX["tile128"]] - a[:, INDEX["top128"]]))
            for metric, a in values.items()}


def report(data):
    result = dict(counts=digest(COUNTS), code=digest(Path(__file__)), protocol=digest(pred.SPEC),
                  lock=digest(pred.LOCK), classes=data["classes"].tolist(),
                  statistics=dict(draws=10000, seed=1234, unit="paired image within dataset",
                                  interval="point, 2.5th and 97.5th percentiles. Exploratory, no multiplicity correction.",
                                  scale="IoU and recall in percent, changes in pp. Other metrics are pooled counts.",
                                  pairs="new minus old. Edits on native valid pixels. fp and alarms use 11 classes.",
                                  class_terms="Per-class IoU pp = tp_pp + fp_pp. Divide by 13 for mIoU contribution.",
                                  interaction="(tile512-top512) minus (tile128-top128).",
                                  domain_gap="CVRG effect minus DensePASS effect. Independent successive samples "
                                             "from one RNG seeded at 1234. Separate R9 draws within domain. "
                                             "Compare pp only. Text also differs in fitted head assignment."),
                  domain_gap={})
    for mode, label in enumerate(MODES):
        rng = np.random.default_rng(1234)
        independent = {}
        for part in REFERENCES:
            where = data["part"] == part
            regions, edits = data["regions"][where, :, mode], data["edits"][where, :, mode]
            w = weights(len(regions))
            stats, values = summarize(regions, edits, w)
            result.setdefault(part, {})[label] = stats
            # Preserve original within-domain replicates, but never pair the same RNG stream across domains.
            sample = draws(len(regions), rng)
            independent[part] = values if np.array_equal(w, sample) else series(regions, sample)[0]
        gap = {name: independent["cvrg"][name] - independent["dense"][name]
               for name in ("miou", "recall", "seam", "interior")}
        pairs = {new + "-" + old: {name: interval(x[:, INDEX[new]] - x[:, INDEX[old]]) for name, x in gap.items()}
                 for new, old in PAIRS}
        result["domain_gap"][label] = dict(pairs=pairs, interaction=interaction(gap))
    return result


def run(stage, workers, folder):
    data = ledger(stage, workers, folder)
    output = report(data)
    if stage in ("score", "summarize"):
        with REPORT.open("x", encoding="utf-8") as stream:
            json.dump(output, stream, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
    require(compare(output, read(REPORT)), "I2 paired summary drift")
    for part in (*REFERENCES, "domain_gap"):
        print("PASS", stage, part, "ca128-all4096 mIoU pp", output[part]["raw"]["pairs"]["ca128-all4096"]["miou"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score", "verify", "recount", "summarize"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cvrg", type=Path, default=ROOT.parent / "data_extra/CVRG-Pano")
    args = parser.parse_args()
    run(args.stage, args.workers, args.cvrg)
