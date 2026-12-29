"""Independent primary-contrast checks from public counts; no access to masks or model code."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

PUBLIC = Path(__file__).resolve().parents[2] / "results/round48_49/cvrg"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def calculate():
    summary = json.loads((PUBLIC / "metrics.json").read_bytes())
    path = PUBLIC / "paired.npz"
    check(sha256(path.read_bytes()).hexdigest() == summary["counts"], "Stale public counts")
    with np.load(path, allow_pickle=False) as f:
        names = f["arms"].tolist()
        classes = f["classes"].tolist()
        hist = f["regions"].sum(2)
    n = len(hist)
    check(n == 76 and len(classes) == 13 and np.all(hist.sum(3) == hist[:, :1].sum(3)), "Sample mismatch")
    draws = np.random.default_rng(1234).multinomial(n, [1 / n] * n, size=10000)
    weights = np.vstack([np.ones(n), draws, 1 - np.eye(n)])
    gt = hist[:, 0].sum(2)
    positives = (gt[:, :11] > 0).sum(1)
    check(positives.sum() == 625 and gt.sum() == 104137404, "Denominator drift")

    # Difference of correct counts divided by the original support of each query.
    delta = (hist[:, names.index("active")] - hist[:, names.index("uniform")]).diagonal(axis1=1, axis2=2)
    changes = delta[:, :11] / gt[:, :11].clip(1)
    r48 = 100 * (weights @ changes) / (weights @ positives)[:, None]

    # For each class let T be intersection, U union, d the new minus old count.
    # (T+dT)/(U+dU) - T/U = (U*dT - T*dU) / (U*(U+dU)).
    def totals(arm):
        matrix = hist[:, names.index(arm)]
        hits = matrix.diagonal(axis1=1, axis2=2)
        return weights @ hits, weights @ (gt + matrix.sum(1) - hits)

    t, u = totals("000")
    t1, u1 = totals("111")
    check(np.all(u > 0) and np.all(u1 > 0), "Unexpected empty union in resamples")
    r49 = 100 * (u * (t1 - t) - t * (u1 - u)) / (u * u1) / 13

    results = {}
    for name, contributions, pair, metric in (("r48", r48, "active-uniform", "recall"),
                                               ("r49", r49, "111-000", "miou")):
        values = contributions.sum(1)
        point = values[0]
        interval = np.percentile(values[1:10001], [2.5, 97.5])
        expected = summary[name]["pairs"][pair][metric]
        check(np.allclose([point, *interval], expected, rtol=0, atol=1e-9), "Primary replay: " + name)
        loo = values[10001:]
        results[name] = dict(primary_pp=expected, leave_one_out_range_pp=[float(loo.min()), float(loo.max())],
                             contribution_pp=dict(zip(classes[:contributions.shape[1]], contributions[0].tolist())))
    return dict(counts=summary["counts"], description="Independent count identities and supplementary "
                "single-image deletion sensitivity. Not a site-level analysis or an additional primary test.",
                **results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["compute", "verify"])
    args = parser.parse_args()
    result = calculate()
    dest = PUBLIC / "checks.json"
    if args.stage == "compute":
        with dest.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    prior = json.loads(dest.read_bytes())
    check(result.keys() == prior.keys() and result["counts"] == prior["counts"], "Input hash")
    for name in ("r48", "r49"):
        for key, values in result[name].items():
            saved = prior[name][key]
            if isinstance(values, dict):
                check(values.keys() == saved.keys(), "Class mismatch")
                saved, values = [saved[c] for c in values], list(values.values())
            check(np.allclose(saved, values, atol=1e-9, rtol=0), "Supplement drift")
        print("PASS", name, result[name]["primary_pp"], "leave one out", result[name]["leave_one_out_range_pp"])
