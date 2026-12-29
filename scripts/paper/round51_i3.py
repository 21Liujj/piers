"""R51 I3. Paired phase-by-order contrasts with a label-free circular geometry check."""
import argparse
import json
from pathlib import Path

from round11_active import ROOT, digest, read, require
from round9_verify import interval, weights
import numpy as np

PUBLIC = ROOT / "results/round51"
COUNTS = PUBLIC / "paired.npz"
REPORT = PUBLIC / "i3.json"
PLAN = ROOT / "results/round44/joint_system/design.json"
ANCHOR = ROOT / "results/round50/i2/paired.npz"
ORDER = ("ca128", "reverse", "shift", "shiftRev")
PAIRS = ((1, 0), (3, 2), (2, 0), (3, 1))
REGIONS = ("interior", "seam")
METRICS = ("miou", "interior", "seam", "seam_minus_interior")
UNITS = {"dense": 100, "cvrg": 76}


def equal(a, b, reason):
    require(np.allclose(a, b, atol=1e-9, rtol=0), reason)


def phase_geometry(starts, phase):
    """Use fixed spatial indices for both temporal orders, before any annotations."""
    width, span = 2048, 512
    starts = (starts + phase) % width
    dx = (np.arange(width) - starts[:, :, None]) % width
    visible = dx < span
    require(np.all(visible.sum((0, 1)) == 3), "Coverage multiplicity")
    tap = np.where(visible, np.sin(np.pi * (dx + .5) / span) ** 2, 0.)
    w = tap / tap.sum((0, 1))
    effective = 1 / (w ** 2).sum((0, 1))
    prior = np.cumsum(visible, axis=1) - visible
    later = np.cumsum(visible[:, ::-1], axis=1)[:, ::-1] - visible
    forward = (w * prior).sum((0, 1))
    reverse = (w * later).sum((0, 1))
    # Reversing a within-group pair exchanges which of its two taper weights sees history.
    exchange = sum(((visible[:, i] & visible[:, j]) * (w[:, i] - w[:, j])).sum(0)
                   for i in range(3) for j in range(i + 1, 3))
    equal(reverse - forward, exchange, "Pairwise opportunity conservation")
    equal(forward + reverse, (w * (visible.sum(1, keepdims=True) - 1)).sum((0, 1)),
          "Lost a co-visible predecessor")
    for field in (forward, reverse, effective):
        equal(field, np.roll(field, span), "Quarter-turn invariance")
    return effective, forward, reverse


def geometry():
    require(digest(PLAN) == "b68dfbb461cd83e521edd6c7a79bf0f298e4e0afcc61a441bf4d17cad6cecae2", "Layout drift")
    g = read(PLAN)["geometry"]
    starts = np.asarray(g["circular"])[g["group_order"]]
    require(starts.shape == (4, 3) and g["window_width"] == 512, "Wrong layout")
    base, shifted = [phase_geometry(starts, phase) for phase in (0, 256)]
    equal(np.roll(np.stack(base), 256, axis=-1), shifted, "Phase translation")
    fields = dict(zip(ORDER, (*base[1:], *shifted[1:]), strict=True))
    d0 = fields["reverse"] - fields["ca128"]
    d1 = fields["shiftRev"] - fields["shift"]
    interaction = d1 - d0
    equal(interaction, -np.roll(interaction, 256), "Half-group antisymmetry")
    result = {}
    for part, width in (("dense", 2048), ("cvrg", 1664)):
        x = np.arange(width)
        columns = (2 * x + 1) * 2048 // (2 * width)
        seam = np.minimum(x, width - x - 1) < width // 16
        result[part] = {}
        for name, use in (("seam", seam), ("interior", ~seam), ("all", np.ones(width, bool))):
            idx = columns[use]
            result[part][name] = dict(columns=int(use.sum()),
                effective_windows=[float(a[0][idx].mean()) for a in (base, shifted)],
                mean_H={key: float(field[idx].mean()) for key, field in fields.items()},
                reversal_H=[float(v[idx].mean()) for v in (d0, d1)],
                interaction_H=float(interaction[idx].mean()))
        require(result[part]["seam"]["interaction_H"] > 0, "Direction hypothesis changed")
        equal(result[part]["all"]["interaction_H"], 0, "Whole-image H must cancel")
    return dict(starts_in_fusion_order=starts.tolist(), shift_columns=256, native=result,
                definition="Normalize the sin-squared taper at each column. H is the weighted count of earlier "
                           "windows in the same reset group covering that column. For each co-visible i<j "
                           "in a group, reversing the scan adds w_i-w_j to H. Effective windows = 1/sum(w^2). "
                           "Values describe potential history, without any attention or accuracy guarantee. "
                           "Phase lists give 0 then +256. Native means use pixel-center backprojection and "
                           "equal column weights independent of labels and ignore masks.")


def pooled(w, array):
    return (w @ array.reshape(len(array), -1)).reshape(len(w), *array.shape[1:])


def intervals(series):
    return {name: interval(values) for name, values in series.items()}


def classwise(terms):
    return [interval(column) for column in terms.T]


def analyze(hist, w):
    """Axes: image, arm, region, ground truth, prediction. All arms share the same draws."""
    gt, pred = hist.sum(-1), hist.sum(-2)
    hits = hist.diagonal(axis1=-2, axis2=-1)
    tp = pooled(w, hits)
    union = pooled(w, gt + pred - hits)
    full_u = union.sum(2)
    full_iou = tp.sum(2) / full_u.clip(1)
    local = tp / union.clip(1)
    terms = dict(miou=full_iou, interior=local[:, :, 0], seam=local[:, :, 1],
                 seam_minus_interior=local[:, :, 1] - local[:, :, 0])
    metrics = {key: value.mean(-1) * 100 for key, value in terms.items()}
    alarm = (gt.sum(2)[:, :, :11] == 0) & (pred.sum(2)[:, :, :11] >= 16)
    metrics.update(correct=tp.sum((2, 3)), alarms=w @ alarm.sum(2))
    arms, pairs, contributions = {}, {}, []
    for i, name in enumerate(ORDER):
        arms[name] = intervals({label: v[:, i] for label, v in metrics.items()})
    for a, b in PAIRS:
        key = ORDER[a] + "-" + ORDER[b]
        delta = {name: v[:, a] - v[:, b] for name, v in metrics.items()}
        delta["added"] = w @ (alarm[:, a] & ~alarm[:, b]).sum(1)
        delta["withdrawn"] = w @ (alarm[:, b] & ~alarm[:, a]).sum(1)
        equal(delta["alarms"], delta["added"] - delta["withdrawn"], "Unpaired alarm counts")
        # R50 symmetric accounting, one exact pooled-IoU decomposition per ordered contrast.
        mid_iou = (full_iou[:, a] + full_iou[:, b]) / 2
        mid_u = (full_u[:, a] + full_u[:, b]) / 2
        numer = tp[:, a] - tp[:, b] - mid_iou[:, None] * (union[:, a] - union[:, b])
        by_region = np.divide(numer, mid_u[:, None], out=np.zeros_like(numer), where=mid_u[:, None] > 0)
        equal(by_region.sum(1), full_iou[:, a] - full_iou[:, b], "Full-IoU regional split")
        parts = 100 * by_region.mean(-1)
        contributions.append(parts)
        pairs[key] = intervals(delta)
        pairs[key]["region_to_full_pp"] = {r: interval(parts[:, j]) for j, r in enumerate(REGIONS)}
        pairs[key]["class_point_pp"] = {name: (100 / 13 * (x[0, a] - x[0, b])).tolist()
                                        for name, x in terms.items()}

    # (R256-F256) - (R0-F0), equivalently (R256-R0) - (F256-F0).
    def contrast(values):
        return (values[:, 3] - values[:, 2]) - (values[:, 1] - values[:, 0])

    effects = {name: contrast(v) for name, v in metrics.items()}
    by_class = {name: contrast(v) * (100 / 13) for name, v in terms.items()}
    for name in METRICS:
        equal(by_class[name].sum(1), effects[name], "Class accounting " + name)
    equal(effects["seam"] - effects["interior"], effects["seam_minus_interior"], "Interaction gap")
    decomposition = contributions[1] - contributions[0]
    equal(decomposition.sum(1), effects["miou"], "Reversal decomposition")
    result = dict(arms=arms, pairs=pairs, interaction=intervals(effects),
                  interaction_class_pp={key: classwise(values) for key, values in by_class.items()},
                  interaction_region_to_full_pp={r: interval(decomposition[:, j]) for j, r in enumerate(REGIONS)})
    return result, effects


def calculate():
    require(digest(ANCHOR) == "53d815f0ed5b26928886461e96cddbd717b96350006383203ebc54725e9d65cb", "R50 drift")
    physical = geometry()
    with np.load(COUNTS, allow_pickle=False) as f, np.load(ANCHOR, allow_pickle=False) as old:
        ids = f["ids"].tolist()
        original = old["ids"].tolist()
        require(set(ids) == set(original) and len(set(ids)) == len(ids) == 176, "Input membership")
        ix = [original.index(key) for key in ids]
        for field in ("part", "gt_sha"):
            require(np.array_equal(f[field], old[field][ix]), "Image metadata " + field)
        for field in ("classes", "regions_order", "modes"):
            require(np.array_equal(f[field], old[field]), "Unpaired metadata " + field)
        names = f["arms"].tolist()
        require(len(names) == len(set(names)) and set(ORDER) <= set(names), "Unknown R51 arms")
        require(f["modes"].tolist() == ["raw", "text"] and f["regions_order"].tolist() == list(REGIONS),
                "Mode or region order")
        hist = f["regions"][:, [names.index(k) for k in ORDER]]
        classes = f["classes"].tolist()
        part = f["part"]
        require(hist.dtype == np.int64 and hist.shape == (176, 4, 2, 2, 13, 13)
                and hist.min() >= 0, "Unexpected counts")
        require(np.array_equal(hist[:, 0], old["regions"][ix, old["arms"].tolist().index("ca128")]),
                "Reference confusion drift")
    truth = hist.sum(-1)
    require(np.all(truth == truth[:, :1, :1]), "Different native support by policy")
    result = dict(code=digest(Path(__file__)), counts=digest(COUNTS), anchor=digest(ANCHOR),
                  bootstrap=digest(Path(__file__).with_name("round9_verify.py")), geometry=physical,
                  hypothesis="Exploratory. Higher opportunity predicts a positive reversal by phase interaction "
                             "on raw seam mIoU. Check lower bound >0 in each cohort. Same images as R50. "
                             "No new site-level test or isolated mediation claim.",
                  statistics="Paired image percentile intervals within cohort. Seed 1234, 10000 draws, no "
                             "multiplicity correction. Triples give point, lower 2.5% and upper 97.5% limits. "
                             "Unknown site grouping on CVRG. Equal-weight 13-class mIoU on pooled counts. "
                             "Zero for empty union. Class contributions are divided by 13. All IoU changes "
                             "are percentage points, others are pixel or alarm counts. Alarms use 11 classes. "
                             "interaction=(shiftRev-shift)-(reverse-ca128). Full-IoU contributions by region "
                             "use R50 symmetric splits within each reversal, differenced across phases.",
                  classes=classes)
    for domain, n in UNITS.items():
        select = part == domain
        require(select.sum() == n, "Wrong cohort")
        valid = truth[select, 0, 0]
        entry = dict(images=n, valid_by_region=valid.sum((0, 2)).tolist(), regions=list(REGIONS),
                     images_with_class=(valid > 0).sum(0).tolist())
        w = weights(n)
        require(w.shape == (10001, n) and np.all(w[0] == 1), "Resampling drift")
        entry["raw"], raw = analyze(hist[select, :, 0], w)
        entry["text"], text = analyze(hist[select, :, 1], w)
        entry["interaction_text_minus_raw"] = intervals({k: text[k] - raw[k] for k in raw})
        entry["raw_seam_direction_supported"] = bool(entry["raw"]["interaction"]["seam"][1] > 0)
        result[domain] = entry
    return result


def compare(actual, archive):
    if isinstance(actual, dict):
        return actual.keys() == archive.keys() and all(compare(value, archive[k]) for k, value in actual.items())
    if isinstance(actual, list):
        return len(actual) == len(archive) and all(compare(a, b) for a, b in zip(actual, archive, strict=True))
    return abs(actual - archive) < 1e-9 if isinstance(actual, float) else actual == archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("geometry", "compute", "verify"))
    args = parser.parse_args()
    if args.stage == "geometry":
        for domain, data in geometry()["native"].items():
            print(domain, data["seam"])
    else:
        result = calculate()
        if args.stage == "compute":
            with REPORT.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, separators=(",", ":"), allow_nan=False)
                stream.write("\n")
        require(compare(result, read(REPORT)), "R51 I3 replay drift")
        for part in UNITS:
            print("PASS", args.stage, part, "raw seam interaction", result[part]["raw"]["interaction"]["seam"])
