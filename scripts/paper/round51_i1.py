"""R51 I1. Paired cost boundaries and partial identification from frozen counts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results/round51/i1.json"
SOURCE = {
    "round48_49/cvrg/paired.npz": "6b4665c9f577c806eec1714ad2b0be1045b03c75023d23a1434f813bd4eb1779",
    "round50/i1.json": "a2c3983a6a4fea4355bb79a315e5131aa5e3af88d1bedd3ce6e33d3082819783",
    "round50/i2/paired.npz": "53d815f0ed5b26928886461e96cddbd717b96350006383203ebc54725e9d65cb",
}
LARGE = 100000  # Existing R50 exploratory bin. Image-class area, never object area.
PAIRS = [("active", "uniform"), ("active", "011"), ("111", "011"), ("uniform", "011"),
         ("111", "active"), ("robust", "active")]
COSTS = [(0, 0), (1, 1), (5, 5), (10, 10), (10, 0), (0, 10)]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ci(x):
    return [float(x[0]), *np.percentile(x[1:], [2.5, 97.5]).tolist()]


def load():
    paths = [ROOT / "results" / p for p in SOURCE]
    for path, expected in zip(paths, SOURCE.values(), strict=True):
        content = path.read_bytes()
        if path.suffix == ".json":
            content = content.replace(b"\r\n", b"\n")
        require(sha256(content).hexdigest() == expected, str(path))
    with np.load(paths[0], allow_pickle=False) as f:
        base = dict(f)
    prior = json.loads(paths[1].read_bytes())
    with np.load(paths[2], allow_pickle=False) as f:
        joint = dict(f)
    mask = joint["part"] == "cvrg"
    require(prior["counts"] == joint["references"][1] == SOURCE["round48_49/cvrg/paired.npz"],
            "Old counts differ")
    require(len(set(base["ids"])) == len(base["ids"]) == 76 and mask.sum() == 76, "Image count")
    for key in ["ids", "gt_sha", "classes", "regions_order"]:
        value = joint[key][mask] if key in ("ids", "gt_sha") else joint[key]
        require(np.array_equal(value, base[key]), key)
    require(joint["modes"].tolist() == ["raw", "text"] and
            base["edit_columns"].tolist() == ["canonical", "valid", "won", "harmed", "wrong_to_wrong"],
            "Schema drift")
    hist = dict(zip(base["arms"].tolist(), base["regions"].transpose(1, 0, 2, 3, 4), strict=True))
    blocks = dict(zip(joint["arms"].tolist(), joint["regions"][mask].transpose(1, 0, 2, 3, 4, 5), strict=True))
    for block, raw, text in [("ca128", "011", "111"), ("all4096", "001", "101")]:
        require(np.array_equal(blocks[block][:, 0], hist[raw]) and np.array_equal(blocks[block][:, 1], hist[text]),
                "R50 full-text anchor drift")
    gt = hist["011"].sum(-1)
    require(gt.shape == (76, 2, 13) and gt.sum() == 104137404 and (gt.sum(1)[:, :11] > 0).sum() == 625,
            "Wrong native denominators")
    edits = dict(zip(map(tuple, base["pairs"].tolist()), base["edits"].transpose(1, 0, 2), strict=True))
    return hist, blocks, edits, gt, prior


def harm_bounds(before, after, edits, large):
    """Outer bounds on correct-to-wrong pixels in large classes, separately per image."""
    # Each cell is a (region, true class) with before/after prediction histograms.
    n = before.sum(-1)
    b, a = [x.diagonal(axis1=-2, axis2=-1) for x in (before, after)]
    _, valid, gained, harmed, switched = edits.T
    require(np.all(valid == gained + harmed + switched) and np.all(edits >= 0)
            and np.array_equal(gained - harmed, (a - b).sum((1, 2))), "Invalid change totals")
    lo = np.maximum(b - a, 0)
    hi = np.minimum(b, n - a)
    # Positive increases of wrong-label columns require damage or a wrong-to-wrong switch.
    v = np.maximum(after - before, 0).sum(-1) - np.maximum(a - b, 0)
    # At least max(v-hi,0) switches must occur in each cell regardless of damage.
    must_switch = np.maximum(v - hi, 0)
    free = switched - must_switch.sum((1, 2))
    require(np.all(free >= 0), "Switch budget")

    def group(mask):
        def total(values):
            return (values * mask[:, None]).sum((1, 2))

        lower = np.maximum(total(lo), total(v - must_switch) - free)
        return lower, total(hi)

    lower, upper = group(large)
    other_low, other_high = group(~large)
    lower = np.maximum(lower, harmed - other_high)
    upper = np.minimum(upper, harmed - other_low)
    require(np.all((0 <= lower) & (lower <= upper) & (upper <= harmed)), "Empty damage bounds")
    return lower, upper


def summary(before, after, gt, draws, edits=None):
    require(all(np.array_equal(h.sum(-1), gt) and h.min() >= 0 for h in (before, after)), "GT mismatch")
    mass = gt.sum(1)
    valid = draws @ mass.sum(1)
    positive = mass[:, :11] > 0
    large = mass >= LARGE
    large[:, 11:] = False
    require(large.sum() == 238, "R50 image-class bin changed")
    h0, h1 = before.sum(1), after.sum(1)
    dt = (h1 - h0).diagonal(axis1=-2, axis2=-1)
    p0, p1 = h0.sum(1)[:, :11], h1.sum(1)[:, :11]
    q = 100 * (draws @ (dt[:, :11] / mass[:, :11].clip(1)).sum(1)) / (draws @ positive.sum(1))
    delta_absent = (p1 - p0) * ~positive
    absent = draws @ delta_absent.sum(1)
    loss = -(draws @ (dt * large).sum(1))
    A, L = 100 * absent / valid, 100 * loss / valid
    added = draws @ ((p0 < 16) & (p1 >= 16) & ~positive).sum(1)
    dropped = draws @ ((p0 >= 16) & (p1 < 16) & ~positive).sum(1)

    def miou(h):
        t = h.diagonal(axis1=-2, axis2=-1)
        return 100 * ((draws @ t) / (draws @ (mass + h.sum(1) - t)).clip(1)).mean(1)

    output = dict(recall_pp=ci(q), miou_pp=ci(miou(h1) - miou(h0)), net_correct=ci(draws @ dt.sum(1)),
                  added=ci(added), withdrawn=ci(dropped), absent_pixels=ci(absent), large_net_loss=ci(loss),
                  A_pp=ci(A), L_pp=ci(L), cost_grid={})
    same = A + L
    # Report no bootstrap ratio if a draw reverses or eliminates the denominator.
    output["net_equal_price"] = dict(point=float(q[0] / same[0]) if same[0] > 0 else None,
        nonpositive_denominator_draws=int((same[1:] <= 0).sum()),
        interval_if_positive=ci(q / same) if np.all(same > 0) else None)
    if edits is not None:
        low, high = harm_bounds(before, after, edits, large)
        require(np.all(low >= -(dt * large).sum(1)), "Net loss exceeds damage lower bound")
        low, high = draws @ low, draws @ high
        growth = draws @ np.maximum(delta_absent, 0).sum(1)
        gross_A, gross_low, gross_high = (100 * x / valid for x in (growth, low, high))
        output["gross"] = dict(absent_growth=ci(growth), harmed_all=ci(draws @ edits[:, 3]),
                               harmed_large_lower=ci(low), harmed_large_upper=ci(high),
                               A_plus_pp=ci(gross_A), H_low_pp=ci(gross_low), H_high_pp=ci(gross_high))
        if q[0] > 0 and gross_low[0] > 0:
            output["gross"]["equal_price_outer"] = [float(q[0] / (gross_A[0] + cost[0]))
                                                     for cost in (gross_high, gross_low)]
    for lam, mu in COSTS:
        net = q - lam * A - mu * L
        row = dict(net=ci(net))
        if edits is not None:
            lower = q - lam * gross_A - mu * gross_high
            upper = q - lam * gross_A - mu * gross_low
            require(np.all((lower <= upper + 1e-10) & (upper <= net + 1e-10)), "Cost ordering")
            row.update(gross_lower=ci(lower), gross_upper=ci(upper))
        output["cost_grid"][f"{lam},{mu}"] = row
    return output, (q, A, L)


def analyze():
    hist, blocks, edits, gt, prior = load()
    draws = np.vstack([np.ones(76), np.random.default_rng(1234).multinomial(76, [1 / 76] * 76, 10000)])
    primary, components = {}, {}
    for new, old in PAIRS:
        change = edits.get((new, old))
        if change is None:
            change = edits[old, new][:, [0, 1, 3, 2, 4]]
        key = new + "-" + old
        primary[key], components[key] = summary(hist[old], hist[new], gt, draws, change)
    for record in prior["comparisons"].values():
        key = record["after"] + "-" + record["before"]
        reference = primary[key]
        for field, expected in (("recall_pp", record["weighting"]["query11_pp"]),
                                ("absent_pixels", record["alarms"]["fp_absent"]),
                                ("large_net_loss", -np.array(record["by_gt_pixels11"]["100000-1384448"]["net11"])[[0, 2, 1]])):
            require(np.allclose(reference[field], expected, rtol=0, atol=1e-9), key + "/" + field)
    # Signed net contrasts telescope. Gross damage is reference dependent.
    for path in (["111-active", "active-011"], ["111-active", "active-uniform", "uniform-011"]):
        combined = sum(np.asarray(components[key]) for key in path)
        require(np.allclose(components["111-011"], combined, rtol=0, atol=1e-9), "Net additivity")
    visual = {}
    for name, pair in blocks.items():
        result, axes = summary(pair[:, 0], pair[:, 1], gt, draws)
        if name == "ca128":
            require(np.array_equal(axes, components["111-011"]), "Shared reference drift")
        diff = np.asarray(axes) - components["111-011"]
        result["minus_ca128"] = {f"{a},{b}": ci(diff[0] - a * diff[1] - b * diff[2]) for a, b in COSTS}
        visual[name] = result
    return dict(code=sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(), inputs=SOURCE,
                evidence="Post hoc CVRG-Pano analysis, 76 images, 625 positive and 211 absent queries. "
                "Unresolved site groups. No fitting, decision threshold change or deployment recommendation.",
                estimates="Point, 2.5th and 97.5th percentiles for 10000 shared paired image draws, seed 1234. "
                "Pointwise sensitivity only. Bound endpoints are resampled separately.",
                rule="New minus old. R = equal-positive 11-class recall change in pp. A = signed change in absent "
                "prediction pixels, L = signed loss of true positives on image-class pairs with >=100000 GT pixels "
                "among channels 0..10. Normalize both by all valid native pixels and multiply by 100. "
                "Grid keys are lambda,mu. Net = R - lambda*A - mu*L. Equal price uses lambda = mu.",
                gross="Gross = R - lambda*A_plus - mu*H. A_plus sums positive absent image-class area increases. "
                "H bounds large correct-to-wrong damage using marginal confusion counts and paired edit totals. "
                "Both use the same per-valid-pixel scale as A. Costs can overlap. Outer bounds need not be sharp. "
                "No joint per-pixel transitions in the public counts. No gross claim across R50 text toggles.",
                contrasts=primary, text160_minus_raw_by_vision=visual)


def same(actual, expected):
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(same(value, expected[key]) for key, value in actual.items())
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(same(a, b) for a, b in zip(actual, expected, strict=True))
    if isinstance(actual, float):
        return abs(actual - expected) < 1e-9
    return actual == expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["compute", "verify"])
    args = parser.parse_args()
    result = analyze()
    if args.stage == "compute":
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with OUTPUT.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    require(same(result, json.loads(OUTPUT.read_bytes())), "R51 I1 replay drift")
    print("PASS", args.stage, result["contrasts"]["active-uniform"]["cost_grid"]["1,1"])
