"""R50 supplementary accounting: class prevalence vs conditional confusion and selection coverage."""
import argparse
import json
from pathlib import Path

import numpy as np

from round11_active import digest, read, require
from round9_verify import draws, interval, weights
import round50_predict as exp

OUTPUT = exp.PUBLIC / "decomposition.json"
COUNTS = exp.PUBLIC / "paired.npz"
METRICS = exp.PUBLIC / "metrics.json"
PARTS = ("dense", "cvrg")


def factors(hist, w):
    matrix = (w @ hist.reshape(len(hist), -1)).reshape(len(w), 2, 13, 13)
    mass = matrix[:, 0].sum(2)
    require(np.array_equal(mass, matrix[:, 1].sum(2)), "Unpaired label masses")
    prevalence = mass / mass.sum(1, keepdims=True)
    conditional = matrix / mass[:, None, :, None].clip(1)
    return prevalence, conditional


def effect(p, q):
    weighted = q * p[:, None, :, None]
    hits = weighted.diagonal(axis1=2, axis2=3)
    union = weighted.sum(2) + weighted.sum(3) - hits
    iou = 100 * hits / union
    return iou[:, 0] - iou[:, 1]


def decompose(regions, parts, arms, pair, index, gap):
    rng = np.random.default_rng(1234)
    sel = [arms.index(a) for a in pair]
    grids = {}
    for part in PARTS:
        hist = regions[parts == part][:, sel, index].sum(2)
        grids[part] = factors(hist, draws(len(hist), rng))
    (pd, qd), (pc, qc) = grids.values()
    valid = (np.minimum(pd, pc) > 0).all(1)
    require(valid[0] and valid.sum() >= 9901, "Too many missing class-conditional rows")
    pd, qd, pc, qc = [a[valid] for a in (pd, qd, pc, qc)]
    dd, cd, dc, cc = effect(pd, qd), effect(pc, qd), effect(pd, qc), effect(pc, qc)
    composition = ((cd - dd) + (cc - dc)) / 2
    conditional = ((dc - dd) + (cc - cd)) / 2
    np.testing.assert_allclose(composition + conditional, cc - dd, rtol=0, atol=1e-10)
    observed = interval((cc - dd).mean(1))
    if valid.all():
        np.testing.assert_allclose(observed, gap, rtol=0, atol=1e-9)
    require(abs(observed[0] - gap[0]) < 1e-9, "Domain contrast drift")
    result = dict(valid_draws=int(valid.sum()) - 1, observed=observed,
                  using_dense_prior_dense_rates=interval(dd.mean(1)),
                  using_cvrg_prior_dense_rates=interval(cd.mean(1)),
                  using_dense_prior_cvrg_rates=interval(dc.mean(1)),
                  using_cvrg_prior_cvrg_rates=interval(cc.mean(1)))
    for name, x in (("prevalence", composition), ("conditional", conditional), ("net", cc - dd)):
        result[name] = dict(pp=interval(x.mean(1)), class_contributions_pp=[interval(v / 13) for v in x.T])
    return result


def anatomy(data, records):
    # Report independent historical windows grouped by the sampling unit (image), not 8n replicates.
    output = {}
    signals = np.asarray([records[key]["diagnostics"] for key in data["ids"]])
    for part in PARTS:
        rows = signals[data["part"] == part]
        means = weights(len(rows)) / len(rows)
        result = {}
        for arm, x in zip(exp.ARMS, rows.transpose(1, 0, 2), strict=True):
            stats = {name: interval(means @ col) for name, col in zip(exp.FIELDS, x.T, strict=True)}
            count = exp.BUDGET[arm]
            stats["rare_selected_pct"] = interval(100 * (means @ x[:, 1]) / count)
            stats["rare_available_pct"] = interval(100 * (means @ x[:, 4]) / 4096)
            stats["retained_entropy_mass_pct"] = interval(
                100 * count * (means @ x[:, 3]) / (4096 * (means @ x[:, 2])))
            result[arm] = stats
        output[part] = result
    return output


def calculate():
    exp.verify()
    metrics = read(METRICS)
    require(metrics["counts"] == digest(COUNTS) and metrics["lock"] == digest(exp.LOCK), "Ledger mismatch")
    with np.load(COUNTS, allow_pickle=False) as src:
        data = dict(src)
    require(data["lock"].item() == digest(exp.LOCK) and data["arms"].tolist() == exp.ARMS, "Lock mismatch")
    results = {}
    for i, mode in enumerate(("raw", "text")):
        effects = {}
        for pair in (("ca128", "all4096"), ("tile128", "top128"), ("tile128", "all4096")):
            key = "-".join(pair)
            gap = metrics["domain_gap"][mode]["pairs"][key]["miou"]
            effects[key] = decompose(data["regions"], data["part"], exp.ARMS, pair, i, gap)
        results[mode] = effects
    return dict(code=digest(Path(__file__)), counts=digest(COUNTS), metrics=digest(METRICS),
                classes=data["classes"].tolist(), selection=anatomy(data, read(exp.LOCK)["records"]),
                domain=results, scope="Post-hoc descriptive standardization, not a causal domain intervention. "
                "Use per-class pixel prevalence and confusion conditional on true class. Split the effect gap "
                "symmetrically over both substitution orders. Omit only resamples missing a conditioning class "
                "from this supplemental calculation. Intervals pointwise. Text heads differ by domain. "
                "Selection summaries average 8 unique history selections per panorama, then weight images equally. "
                "Entropy share is a ratio of sums, not attention mass or correctness.")


def compare(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(compare(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(compare(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float):
        return abs(a - b) < 1e-8
    return a == b


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("compute", "verify"))
    args = parser.parse_args()
    report = calculate()
    if args.stage == "compute":
        exp.write(OUTPUT, report)
    require(compare(report, read(OUTPUT)), "R50 decomposition drift")
    d = report["domain"]["raw"]["ca128-all4096"]
    print("PASS", args.stage, d["valid_draws"], "class prevalence", d["prevalence"]["pp"],
          "conditional confusion", d["conditional"]["pp"])
