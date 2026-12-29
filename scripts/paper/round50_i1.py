"""Exploratory I1 accounting from locked CVRG-Pano confusion matrices. CPU only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/round48_49/cvrg"
OUTPUT = ROOT / "results/round50/i1.json"
HASH = "6b4665c9f577c806eec1714ad2b0be1045b03c75023d23a1434f813bd4eb1779"
PAIRS = {"active-uniform": ("active", "uniform"), "active-raw": ("active", "011"),
         "full-raw": ("111", "011")}
BINS = [1, 1000, 10000, 100000, 1664 * 832 + 1]


def check(test, msg):
    if not test:
        raise ValueError(msg)


def close(x, y, msg):
    check(np.allclose(x, y, atol=1e-9, rtol=0), msg)


def ci(values):
    return [float(values[0]), *np.percentile(values[1:], [2.5, 97.5]).tolist()]


def decompose(gt, change, draws):
    # GT and change are indexed by image and true class. Zero-area rows have zero weight.
    g, dt = gt[:, :11], change[:, :11]
    n = draws @ (g > 0)
    mass = draws @ g
    total, npos = mass.sum(1), n.sum(1)
    sum_r = draws @ (dt / g.clip(1))
    check(np.all((n > 0) | (mass == 0)) and min(npos) > 0, "Bad group")
    # First move only the between-class weights, keeping within-class query weights equal.
    query = 100 * sum_r.sum(1) / npos
    hybrid = 100 * (mass * sum_r / n.clip(1)).sum(1) / total
    pixels11 = 100 * (draws @ dt.sum(1)) / total
    pixels13 = 100 * (draws @ change.sum(1)) / (draws @ gt.sum(1))
    between, within = hybrid - query, pixels11 - hybrid
    scope = pixels13 - pixels11
    close(query + between + within + scope, pixels13, "Weight decomposition")
    # Independent within-class sum of centered deviations, evaluated at the original sample.
    centered = sum(((g[v, c] - g[v, c].mean()) * dt[v, c] / g[v, c]).sum()
                   for c, v in enumerate((g > 0).T) if v.any())
    close(100 * centered / total[0], within[0], "Within-class covariance")
    return dict(query11_pp=ci(query), hybrid11_pp=ci(hybrid), pixel11_pp=ci(pixels11),
                pixel13_pp=ci(pixels13), between_pp=ci(between), within_pp=ci(within), scope_pp=ci(scope),
                net11=ci(draws @ dt.sum(1)), net_other=ci(draws @ change[:, 11:].sum(1)),
                net13=ci(draws @ change.sum(1)), positive_pairs=int(npos[0]), pixels11=int(total[0]))


def strata(gt, delta, draws, classes, regions):
    """Additive partitions. All recall contributions use each query's full-image GT denominator."""
    gt_full = gt.sum(1)
    hits = delta.diagonal(axis1=2, axis2=3)
    fp = delta.sum(2) - hits
    positive = gt_full[:, :11] > 0
    recall = hits[:, :, :11] / gt_full[:, None, :11].clip(1)
    denominator = draws @ positive.sum(1)
    total_net = draws @ hits.sum((1, 2))
    total_recall = 100 * (draws @ recall.sum((1, 2))) / denominator
    by_region = {}
    for j, region in enumerate(regions):
        mass = gt[:, j].sum(1)
        net = draws @ hits[:, j].sum(1)
        by_region[region] = dict(valid=int(mass.sum()), net13=ci(net), local_pixel13_pp=ci(100 * net / (draws @ mass)),
                                 recall_contribution_pp=ci(100 * (draws @ recall[:, j].sum(1)) / denominator),
                                 fp11=ci(draws @ fp[:, j, :11].sum(1)))
    by_class = {}
    for c, name in enumerate(classes):
        row = dict(positive_images=int((gt_full[:, c] > 0).sum()), gt_pixels=int(gt_full[:, c].sum()),
                   net=ci(draws @ hits[:, :, c].sum(1)), fp=ci(draws @ fp[:, :, c].sum(1)))
        if c < 11:
            row["recall_contribution_pp"] = ci(100 * (draws @ recall[:, :, c].sum(1)) / denominator)
        row["regions"] = {}
        for j, region in enumerate(regions):
            part = dict(gt_pixels=int(gt[:, j, c].sum()), net=ci(draws @ hits[:, j, c]), fp=ci(draws @ fp[:, j, c]))
            if c < 11:
                part["recall_contribution_pp"] = ci(100 * (draws @ recall[:, j, c]) / denominator)
            row["regions"][region] = part
        by_class[name] = row
    by_area = {}
    sum_rec, sum_net = np.zeros_like(total_recall), np.zeros_like(total_net)
    for lo, hi in zip(BINS[:-1], BINS[1:], strict=True):
        selected = (gt_full[:, :11] >= lo) & (gt_full[:, :11] < hi)
        rec = 100 * (draws @ (recall.sum(1) * selected).sum(1)) / denominator
        net = draws @ (hits[:, :, :11].sum(1) * selected).sum(1)
        sum_rec += rec
        sum_net += net
        by_area[f"{lo}-{hi - 1}"] = dict(queries=int(selected.sum()), pixels=int(gt_full[:, :11][selected].sum()),
                                         net11=ci(net), recall_contribution_pp=ci(rec))
    close(sum_rec, total_recall, "Area contribution drift")
    close(sum_net, draws @ hits[:, :, :11].sum((1, 2)), "Area counts")
    close(sum(row["net"][0] for row in by_class.values()), total_net[0], "Class counts")
    close(sum(row["net13"][0] for row in by_region.values()), total_net[0], "Region counts")
    return dict(by_class=by_class, by_region=by_region, by_gt_pixels11=by_area,
                confusion_delta=delta.sum(0).tolist())


def alarm_events(data, gt, before, after, draws, classes):
    # Original 011 canonical support sets the veto. Alarms use native valid pixels.
    base = data["arms"].tolist().index("011")
    original = data["areas"][:, base, :11]
    raw_native = data["regions"][:, base].sum((1, 2))[:, :11]
    absent = gt[:, :11] == 0
    pred = [arm.sum(2)[:, :, :11] for arm in (before, after)]
    b, a = [entry.sum(1) for entry in pred]
    add = absent & (b < 16) & (a >= 16)
    drop = absent & (b >= 16) & (a < 16)
    # A vetoed class can lose different amounts in two text arms. Compare each with raw.
    check(np.all((original >= 16) | ((a <= raw_native) & (b <= raw_native))), "Unsupported expansion")
    events = []
    for i, c in zip(*np.where(add | drop), strict=True):
        events.append(dict(id=str(data["ids"][i]), category=classes[c], action="added" if add[i, c] else "withdrawn",
                           canonical_011=int(original[i, c]), native_011=int(raw_native[i, c]),
                           native_before=int(b[i, c]), native_after=int(a[i, c]),
                           before_by_region=pred[0][i, :, c].tolist(), after_by_region=pred[1][i, :, c].tolist()))
    tp = [entry.sum(1)[:, :11, :11].diagonal(axis1=-2, axis2=-1) for entry in (before, after)]
    dfp = (a - b) - (tp[1] - tp[0])
    # Binary alarms cannot expose additional false area in already-active alarms.
    states = dict(added=add, withdrawn=drop, persistent=absent & (a >= 16) & (b >= 16),
                  subthreshold=absent & (a < 16) & (b < 16))
    check(np.array_equal(sum(mask.astype(int) for mask in states.values()), absent), "Alarm partition")
    by_state = {}
    for name, mask in states.items():
        by_state[name] = dict(queries=int(mask.sum()), before_pixels=int(b[mask].sum()), after_pixels=int(a[mask].sum()),
                              delta_pixels=ci(draws @ (dfp * mask).sum(1)))
    by_class = {name: ci(draws @ (dfp[:, c] * absent[:, c])) for c, name in enumerate(classes[:11])}
    return dict(added=ci(draws @ add.sum(1)), withdrawn=ci(draws @ drop.sum(1)), events=events,
                fp11=ci(draws @ dfp.sum(1)), fp_absent=ci(draws @ (dfp * absent).sum(1)),
                fp_present=ci(draws @ (dfp * ~absent).sum(1)), absent_by_state=by_state, absent_by_class=by_class)


def analyze():
    source = SOURCE / "paired.npz"
    check(sha256(source.read_bytes()).hexdigest() == HASH, "R48/49 counts changed")
    scores = json.loads((SOURCE / "metrics.json").read_bytes())
    with np.load(source, allow_pickle=False) as f:
        data = {key: f[key] for key in ("ids", "classes", "arms", "regions", "regions_order", "areas", "lock")}
    check(scores["counts"] == HASH and data["lock"].item() == scores["lock"], "Source lock mismatch")
    names, classes, regions = [data[k].tolist() for k in ("arms", "classes", "regions_order")]
    hist = data["regions"]
    n = len(data["ids"])
    check(n == len(set(data["ids"])) == 76 and hist.shape == (76, 38, 2, 13, 13)
          and regions == ["interior", "seam"] and np.all(hist >= 0), "Unexpected archive")
    gt = hist[:, 0].sum(-1)
    check(np.all(hist.sum(-1) == gt[:, None]) and gt.sum() == 104137404
          and (gt.sum(1)[:, :11] > 0).sum() == 625, "GT or support mismatch")
    draws = np.vstack([np.ones(n), np.random.default_rng(1234).multinomial(n, [1 / n] * n, size=10000)])
    results = {}
    for pair, (new, old) in PAIRS.items():
        before, after = [hist[:, names.index(arm)] for arm in (old, new)]
        delta = after - before
        change = delta.sum(1).diagonal(axis1=1, axis2=2)
        weights = decompose(gt.sum(1), change, draws)
        alarms = alarm_events(data, gt.sum(1), before, after, draws, classes)
        expected = scores["r48"]["pairs"][pair]
        for name, computed in (("recall", weights["query11_pp"]), ("correct", weights["net13"]),
                               ("fp", alarms["fp11"]), ("added", alarms["added"]), ("withdrawn", alarms["withdrawn"])):
            close(computed, expected[name], "R48 mismatch " + pair + "/" + name)
        results[pair] = dict(after=new, before=old, weighting=weights, alarms=alarms,
                             **strata(gt, delta, draws, classes, regions))
    return dict(counts=HASH, code=sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                interpretation="Exploratory reanalysis of the same 76 CVRG images. Accounting identities do not "
                "establish causal attribution, new validation or generalization to independent sites.",
                sampling="Point then pointwise paired 95% image percentile limits, 10000 draws, seed 1234.",
                axes=dict(classes=classes, regions=regions, confusion_delta="region, true class, predicted class"),
                units="Pixel counts and percentage points. Hybrid uses class GT mass and equal query weights within "
                "class. Between = hybrid minus query11, within = pixel11 minus hybrid, scope = pixel13 minus pixel11. "
                "Contributions use whole-image per-query support and the global 11-class positive query count. "
                "Exploratory size bins split total native GT pixels per image-class pair, not object instances.",
                comparisons=results)


def compare(actual, archived):
    if isinstance(actual, dict):
        return actual.keys() == archived.keys() and all(compare(v, archived[k]) for k, v in actual.items())
    if isinstance(actual, list):
        return len(actual) == len(archived) and all(compare(a, b) for a, b in zip(actual, archived, strict=True))
    if isinstance(actual, float):
        return abs(actual - archived) < 1e-9
    return actual == archived


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["compute", "verify"])
    args = parser.parse_args()
    report = analyze()
    if args.stage == "compute":
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with OUTPUT.open("x", encoding="utf-8") as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")
    check(compare(report, json.loads(OUTPUT.read_bytes())), "R50 I1 replay drift")
    print("PASS", args.stage, report["comparisons"]["active-uniform"]["weighting"])
