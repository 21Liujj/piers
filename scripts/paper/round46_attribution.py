"""Post-hoc linear expectations conditional on the locked R46 propagation counts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from round9_verify import interval, weights
from round46_counts import COUNTS, INDEX, OUT, PUBLIC, ROOT, demand, digest, fingerprint, inputs, prior, read, require, verify
from round46_score import REPORT, ledger, save

TALLIES = PUBLIC / "allocation.npz"
SUMMARY = PUBLIC / "allocation.json"
NAMES = ("image_random", "pair_random", "robust", "unrestricted")


def fractions(proposals, selected):
    require(np.all((0 <= selected) & (selected <= proposals)), "Invalid quota")
    image = np.full(proposals.shape, selected.sum() / max(1, proposals.sum()))
    pair = selected / proposals.clip(1)
    require(np.isclose(image @ proposals, selected.sum()) and np.isclose(pair @ proposals, selected.sum()), "Unequal budget")
    return image, pair


def collect(job):
    item, record = job
    with np.load(OUT / (item[0] + ".npz"), allow_pickle=False) as archive:
        pred = archive["pred"]
    for name in ("active", "active_spread", "robust"):
        require(fingerprint(pred[INDEX[name]]) == record["sha"][name], "Mask drift")
    base, spread, robust = [pred[INDEX[name]] for name in ("active", "active_spread", "robust")]
    changed = spread != base
    accepted = robust != base
    require(np.all(~accepted | (changed & (robust == spread))), "Non-nested selection")
    code = base.astype(np.int32) * 13 + spread
    proposals = np.bincount(code[changed], minlength=169)
    selected = np.bincount(code[accepted], minlength=169)
    require(proposals.sum() == record["proposals"] and selected.sum() == record["robust"], "Count drift")
    gt = demand.oof.prior.truth(item)
    rows = np.arange(len(gt)) * 400 // len(gt)
    valid = (gt < 13) & changed[rows]
    labels = gt[valid]
    pair = code[rows][valid]
    won = labels == pair % 13
    harmed = labels == pair // 13
    denominator = np.bincount(gt[gt < 13], minlength=13).clip(1)
    net = won.astype(float) - harmed
    recall = 100 * net * (labels < 11) / denominator[labels]
    actual = accepted[rows][valid]
    image, conditional = fractions(proposals, selected)
    decisions = np.stack([image[pair], conditional[pair], actual, np.ones(len(pair))])
    return decisions @ np.stack([net, recall], axis=1)


def run(stage, workers):
    data = ledger("verify", 1)
    records = verify(inputs()[0])
    if stage == "count":
        require(not TALLIES.exists() and not SUMMARY.exists(), "Existing post-hoc audit")
        items, _ = prior.jobs(demand.oof.prior.REFERENCE, ROOT.parent / "data")
        with ProcessPoolExecutor(workers) as executor:
            values = np.stack(list(executor.map(collect, [(item, records[item[0]]) for item in items])))
        with TALLIES.open("xb") as stream:
            np.savez_compressed(stream, ids=data["ids"], expected=values, policies=NAMES, counts=digest(COUNTS))
    with np.load(TALLIES, allow_pickle=False) as archive:
        require(np.array_equal(archive["ids"], data["ids"]) and np.array_equal(archive["policies"], NAMES)
                and archive["counts"].item() == digest(COUNTS), "Changed post-hoc reference")
        values = archive["expected"]
    full = data["regions"].sum(2)
    support = full[:, 0].sum(-1)[:, :11]
    hits = full.diagonal(axis1=-2, axis2=-1).astype(float)
    for index, arm in ((2, "robust"), (3, "active_spread")):
        delta = hits[:, INDEX[arm]] - hits[:, INDEX["active"]]
        np.testing.assert_allclose(values[:, index, 0], delta.sum(1), atol=1e-9, rtol=0)
        np.testing.assert_allclose(values[:, index, 1], 100 * (delta[:, :11] / support.clip(1)).sum(1), atol=1e-8, rtol=0)
    groups = {}
    for part in demand.parent.PLAN["cohorts"]:
        use = data["part"] == part
        draws = weights(int(use.sum()))
        positive = draws @ (support[use] > 0).sum(1)
        groups[part] = {}
        for index, metric in enumerate(("net", "recall")):
            sample = draws @ values[use, :, index]
            if metric == "recall":
                sample /= positive[:, None]
            result = {name: interval(vector) for name, vector in zip(NAMES, sample.T, strict=True)}
            result.update(quotas=interval(sample[:, 1] - sample[:, 0]), locations=interval(sample[:, 2] - sample[:, 1]),
                          total=interval(sample[:, 2] - sample[:, 0]))
            groups[part][metric] = result
            print(part, metric, {name: np.round(result[name], 5).tolist() for name in ("image_random", "pair_random", "quotas", "locations", "total")})
    report = dict(scope="Post-hoc conditional uniform subset expectations; not an independent or fitted policy",
                  reference=digest(REPORT), tallies=digest(TALLIES), code=digest(Path(__file__)), groups=groups)
    if stage == "count":
        save(SUMMARY, report)
    require(demand.oof.compare(read(SUMMARY), report), "Post-hoc replay drift")
    print("PASS exact conditional expectations", stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("count", "verify"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    run(args.stage, args.workers)