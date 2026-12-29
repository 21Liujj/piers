"""R50 I3. Paired layout diagnostics and an exact regional accounting of pooled IoU."""
import argparse
import json
from pathlib import Path

from round11_active import ROOT, digest, read, require
from round9_verify import interval, weights
import numpy as np

SOURCE = ROOT / "results/round44/joint_system"
TARGET = ROOT / "results/round48_49/cvrg"
OUT = ROOT / "results/round50/i3.json"
FILES = {
    SOURCE / "paired.npz": "3c848fb078c6fad37a2d512dc099a651cbf38e52e7a9879251d92f853f92ed3e",
    SOURCE / "design.json": "b68dfbb461cd83e521edd6c7a79bf0f298e4e0afcc61a441bf4d17cad6cecae2",
    SOURCE / "protocol.json": "11951ce9da2544ab4be609050fd74672b6bfcf354b36c63b12aa615aa93c3432",
    SOURCE / "metrics.json": "da94a250d58d518aa6ec54e51f65e5442df25c1c5bd2c39b209f34e9d0ef9f24",
    TARGET / "paired.npz": "6b4665c9f577c806eec1714ad2b0be1045b03c75023d23a1434f813bd4eb1779",
    TARGET / "protocol.json": "af27ffc6c94e34b8123fa9f056206a6d599d90a841cfb91050b79dab2aa8f32e",
    TARGET / "metrics.json": "9641bb30828d8eff166c5220a92e451d72a314fbc0bb01743fdedee5e47a83a3",
}
REGIONS = ("interior", "seam")
PREFIXES = ("00", "01", "10", "11")
NAMES = ("miou", "interior", "seam", "seam_minus_interior", "interior_to_full", "seam_to_full")


def equal(a, b, why):
    require(np.allclose(a, b, atol=1e-9, rtol=0), why)


def layout(plan):
    """Compute potential coverage on the canonical canvas; no attention weights are assumed."""
    _, width = plan["canonical_hw"]
    patch = plan["window_width"]
    x = np.arange(width)
    seam = np.minimum(x, width - 1 - x) < width // 16
    require((width, patch) == (2048, 512), "Unexpected canonical geometry")
    result = {}
    for key in ("linear", "circular"):
        starts = np.array(plan[key])[plan["group_order"]]
        require(starts.shape == (4, 3), "History partition")
        dx = (x - starts[:, :, None]) % width
        sees = dx < patch
        count = sees.sum((0, 1))
        require(count.min() > 0 and count.sum() == 12 * patch, "Wrong coverage")
        require((count[seam] == 1).all() if key == "linear" else (count == 3).all(), "Seam geometry")
        taper = np.where(sees, np.sin(np.pi * (dx + .5) / patch) ** 2, 0.)
        weight = taper / taper.sum((0, 1))
        previous = np.cumsum(sees, axis=1) - sees
        effective = 1 / (weight ** 2).sum((0, 1))
        same_column = (weight * previous).sum((0, 1))
        result[key] = {}
        for region, m in zip(REGIONS, (~seam, seam)):
            result[key][region] = dict(columns=int(m.sum()), exposures=int(count[m].sum()),
                coverage_frequency={str(int(k)): int((count[m] == k).sum()) for k in np.unique(count[m])},
                mean_effective_windows=float(effective[m].mean()),
                mean_prior_same_column_windows=float(same_column[m].mean()))
    return result


def pooled(draws, values):
    return (draws @ values.reshape(len(values), -1)).reshape((len(draws), *values.shape[1:]))


def contrast(h, draws):
    """Axes are sampling unit, linear/circular, interior/seam, true class, predicted class."""
    truth, predicted = h.sum(-1), h.sum(-2)
    hit = h.diagonal(axis1=-2, axis2=-1)
    union = truth + predicted - hit
    t, u = pooled(draws, hit), pooled(draws, union)
    local_iou = t / u.clip(1)
    global_u = u.sum(2)
    global_iou = t.sum(2) / global_u.clip(1)
    local_delta = local_iou[:, 1] - local_iou[:, 0]
    full_delta = global_iou[:, 1] - global_iou[:, 0]

    # T = U * IoU. Delta of a product equals mean(U)*delta(IoU) + mean(IoU)*delta(U).
    # Use zero for an empty union. If both global unions vanish, both regional terms vanish.
    numerator = (t[:, 1] - t[:, 0]) - global_iou.mean(1)[:, None] * (u[:, 1] - u[:, 0])
    denominator = global_u.mean(1)[:, None]
    parts = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    equal(parts.sum(1), full_delta, "Class-wise regional attribution")
    by_class = np.stack([full_delta, local_delta[:, 0], local_delta[:, 1],
                         local_delta[:, 1] - local_delta[:, 0], parts[:, 0], parts[:, 1]], axis=1)
    by_class *= 100 / 13
    values = by_class.sum(-1)
    equal(values[:, 4] + values[:, 5], values[:, 0], "Decomposition of pooled mIoU")
    net = draws @ (hit[:, 1] - hit[:, 0]).sum(-1)
    alarm = (truth.sum(2)[:, :, :11] == 0) & (predicted.sum(2)[:, :, :11] >= 16)
    return values, by_class, dict(
        net_correct={name: interval(net[:, i]) for i, name in enumerate(REGIONS)},
        alarms_added=interval(draws @ (alarm[:, 1] & ~alarm[:, 0]).sum(1)),
        alarms_withdrawn=interval(draws @ (alarm[:, 0] & ~alarm[:, 1]).sum(1)))


def describe(values):
    return {name: interval(values[:, i]) for i, name in enumerate(NAMES)}


def analyze(hist, arms, reference, unit):
    n = len(hist)
    require(hist.dtype == np.int64 and hist.shape == (n, len(arms), 2, 13, 13)
            and hist.min() >= 0 and n == reference["images"], "Unexpected regional counts")
    support = hist[:, 0].sum(-1)
    require(np.all(hist.sum(-1) == support[:, None]) and int(support.sum()) == reference["valid"],
            "Policy-specific ground-truth support")
    draws = weights(n)
    require(draws.shape == (10001, n) and np.all(draws[0] == 1) and np.all(draws.sum(1) == n),
            "Unexpected bootstrap weights")
    series, conditions = {}, {}
    for prefix in PREFIXES:
        before, after = prefix + "0", prefix + "1"
        pair = [arms.index(before), arms.index(after)]
        values, terms, info = contrast(hist[:, pair], draws)
        series[prefix] = values
        report = describe(values)
        for key in NAMES[:4]:
            expected = reference["arms"][after][key][0] - reference["arms"][before][key][0]
            equal(report[key][0], expected, "Existing conditional estimate")
            if prefix == "11":
                equal(report[key], reference["pairs"]["111-110"][key], "Existing conditional interval")
        by_class = {k: terms[0, j].tolist() for j, k in enumerate(NAMES)}
        conditions[after + "-" + before] = dict(pp=report, class_contribution_pp=by_class, **info)
        if prefix == "11":
            conditions["111-110"]["class_intervals_pp"] = {
                k: [interval(column) for column in terms[:, j].T] for j, k in enumerate(NAMES)}
            # Fixed deletion of each class, without changing any image, prediction or confusion matrix.
            # For the exploratory two-class deletion, choose once by the point estimate, never per draw.
            gap = terms[:, NAMES.index("seam_minus_interior")]
            largest = np.argsort(-gap[0], kind="stable")[:2]
            conditions["111-110"]["gap_sensitivity"] = dict(
                leave_one_class_out_pp=[interval((gap.sum(1) - term) * 13 / 12) for term in gap.T],
                largest_two_indices=largest.tolist(),
                remaining_contribution_pp=interval(np.delete(gap, largest, axis=1).sum(1)),
                leave_largest_two_out_pp=interval(np.delete(gap, largest, axis=1).sum(1) * 13 / 11))
    mean = describe(sum(series.values()) / 4)
    for key in NAMES[:4]:
        equal(mean[key], reference["effects"][key]["I3"], "Existing averaged layout effect")
    interactions = {}
    for name, contrast_values in {
        "I1:I3": ((series["10"] - series["00"]) + (series["11"] - series["01"])) / 2,
        "I2:I3": ((series["01"] - series["00"]) + (series["11"] - series["10"])) / 2,
        "I1:I2:I3": (series["11"] - series["10"]) - (series["01"] - series["00"]),
    }.items():
        interactions[name] = describe(contrast_values)
        for key in NAMES[:4]:
            equal(interactions[name][key], reference["effects"][key][name], "Interaction mismatch")
    return dict(unit=unit, images=n, valid_pixels=support.sum((0, 2)).tolist(),
                images_with_class=(support > 0).sum(0).tolist(), conditions=conditions, mean_pp=mean,
                interactions_pp=interactions)


def calculate():
    require(all(digest(path) == expected for path, expected in FILES.items()), "Frozen inputs changed")
    plan = read(SOURCE / "design.json")
    old = read(SOURCE / "protocol.json")
    new = read(TARGET / "protocol.json")
    previous = read(SOURCE / "metrics.json")["versions"]["online"]
    external = read(TARGET / "metrics.json")["r49"]
    groups = {}
    for folder in (SOURCE, TARGET):
        with np.load(folder / "paired.npz", allow_pickle=False) as archive:
            ids = archive["ids"].tolist()
            arms = archive["arms"].tolist()
            require(archive["regions_order"].tolist() == list(REGIONS) and len(set(ids)) == len(ids)
                    and len(set(arms)) == len(arms), "Order or duplicate drift")
            if folder == SOURCE:
                for field, source in (("ids", "key"), ("groups", "group"), ("part", "part")):
                    require(archive[field].tolist() == [row[source] for row in old["inputs"]], "R44 unit mismatch")
                hist = archive["regions"][:, archive["versions"].tolist().index("online")]
                for key, n in plan["cohorts"].items():
                    select = archive["part"] == key
                    require(select.sum() == n == len(set(archive["groups"][select])), "Repeated R44 unit")
                    groups[key] = analyze(hist[select], arms, previous[key], "image" if key == "dense" else "site")
            else:
                require(ids == list(new["inputs"]) and archive["classes"].tolist() == old["classes"],
                        "CVRG membership or classes")
                groups["cvrg"] = analyze(archive["regions"], arms, external, "image; independent sites unknown")
    return dict(code=digest(Path(__file__)), inputs={p.relative_to(ROOT).as_posix(): h for p, h in FILES.items()},
        resampling=digest(Path(__file__).with_name("round9_verify.py")),
        scope="Exploratory R50 diagnostic of R44 online and R49. Same periodic preprocessing. "
              "Layout changes both overlap and access to within-group history. No isolated causal mechanism.",
        statistics="Circular minus linear, fixed text and memory. Each cohort uses 10000 paired draws, seed 1234. "
                   "Triples = point, 2.5th and 97.5th percentiles. No pooling across cohorts or multiplicity adjustment. "
                   "CVRG intervals describe image resampling. IoU uses zero for empty union.",
        accounting="Class entries include 100/13. seam_minus_interior compares regional mIoU changes. "
                   "Region r contributes (delta TP_r - mean(full IoU) * delta union_r) / mean(full union) "
                   "to each class's pooled IoU change. Mean is across the two layouts. This accounting is symmetric.",
        sensitivity="For 111-110, omit one class at a time from the seam-minus-interior contrast and average "
                    "over 12 classes. Also omit the two largest signed contributions to the original gap. "
                    "Post-hoc selection held fixed in all draws. The remaining contribution retains divisor 13, "
                    "while leave_largest_two_out_pp uses divisor 11. These are descriptive sensitivity checks.",
        geometry_definition="Per canonical column, normalize the sin-squared taper across windows. Average 1/sum(w^2) "
                            "and the weighted number of earlier windows covering the column in the same reset group. "
                            "Potential overlap only. No feature retention or attention is inferred.",
        regions=list(REGIONS), classes=old["classes"], geometry=layout(plan["geometry"]), cohorts=groups)


def compare(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(compare(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(compare(i, j) for i, j in zip(a, b))
    if isinstance(a, float):
        return isinstance(b, (int, float)) and abs(a - b) < 1e-9
    return a == b


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("compute", "verify"))
    args = parser.parse_args()
    result = calculate()
    if args.stage == "compute":
        OUT.parent.mkdir(parents=True, exist_ok=True)
        with OUT.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    require(compare(result, read(OUT)), "R50 I3 replay drift")
    for part, stats in result["cohorts"].items():
        v = stats["conditions"]["111-110"]["pp"]
        print("PASS", part, "seam minus interior", v["seam_minus_interior"],
              "regional contributions to full", v["seam_to_full"][0], v["interior_to_full"][0])
