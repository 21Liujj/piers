"""Exploratory R27 follow-up: common source-predicted quotas, frozen within-pair ranks."""
import argparse
from pathlib import Path

import numpy as np

from round27_i1_local import (ARMS, C, PUBLIC, RIDGE, SIZE, VISUAL, compare, digest, fit,
                              inputs, interval, read, require, save, summarize, verify_reference, weights)

DESIGN = "2bbc73d2c23429f1f318f1f99eeb7489454e14b12ab28350159c5737ba2d6c99"
LOCK = PUBLIC / "abstain_decisions.json"
REPORT = PUBLIC / "abstain_metrics.json"


def select(data, train):
    require(digest(PUBLIC / "abstain_design.json") == DESIGN, "Changed follow-up protocol")
    with np.load(PUBLIC / "fit.npz", allow_pickle=False) as archive:
        require(np.array_equal(archive["ids"], data["ids"][train]), "Source order")
        counts = archive["counts"]
    original, record = fit(data, train, counts)
    require(compare(record, read(PUBLIC / "decisions.json")), "Changed fixed-half decisions")
    use = train[data["owner"]]
    geom = data["geom"]
    mean, scale = geom[use].mean(0), geom[use].std(0).clip(1e-6)
    design = np.column_stack([np.ones(len(geom)), (geom - mean) / scale, np.eye(C * C)[data["pair"]]])
    src, dst = data["src"], data["dst"]
    rows = np.arange(len(counts))
    target = (counts[rows, dst[use]] - counts[rows, src[use]]) / SIZE
    source = design[use]
    penalty = np.diag([0.] + [RIDGE] * (design.shape[1] - 1))
    beta = np.linalg.solve(source.T @ source + penalty, source.T @ target)
    gain = design @ beta
    require(np.isfinite(gain).all() and abs((gain[use] - target).mean()) < 1e-10, "Invalid quota fit")
    group, lengths = data["group"], data["lengths"]
    half = lengths // 2
    quota = np.minimum(half, np.bincount(group[gain > 0], minlength=len(half)))

    # Reconstruct the original within-pair order and verify the full prefix before truncation.
    change = data["sim"][:, 0].astype(float) - data["sim"][:, 1]
    index = np.arange(len(group))
    contrasts = [change[index, (dst + shift) % C] - change[index, (src + shift) % C] for shift in range(C)]
    features = np.column_stack([geom, np.sqrt(np.mean(change ** 2, axis=1)), *contrasts])
    from round27_i1_local import centered
    features = centered(features, group, lengths) / record["scale"]
    new = np.zeros_like(original)
    ranks = np.arange(len(group)) - np.repeat(lengths.cumsum() - lengths, lengths)
    for position, name in enumerate(ARMS):
        model = record["models"][name]
        score = features[:, model["columns"]] @ model["coefficients"]
        order = np.lexsort((data["tile"], -score, group))
        require(np.array_equal(original[position, order], ranks < half[group[order]]), "Rank drift")
        new[position, order] = ranks < quota[group[order]]
        require(np.array_equal(np.bincount(group[new[position]], minlength=len(half)), quota), "Budget")
    require(not (new & ~original).any(), "New action outside original selection")
    result = dict(design=DESIGN, code=digest(Path(__file__)), parent=digest(PUBLIC / "decisions.json"),
                  mean=mean.tolist(), scale=scale.tolist(), beta=beta.tolist(), quota=quota.tolist(),
                  shape=list(new.shape), packed=np.packbits(new).tobytes().hex())
    return new, original, result


def diagnostics(data, labels, subset, aligned, previous):
    use = subset[data["owner"]]
    owner = (subset.cumsum() - 1)[data["owner"][use]]
    group = data["group"][use]
    index = np.flatnonzero(use)
    net = labels[index, data["dst"][use]] - labels[index, data["src"][use]]
    delta = net * (aligned[use].astype(int) - previous[use].astype(int))
    paired = weights(int(subset.sum())) @ np.bincount(owner, weights=delta, minlength=int(subset.sum()))
    best = np.zeros(len(index), bool)
    negative_groups = 0
    for key in np.unique(group):
        members = np.flatnonzero(group == key)
        top = members[np.argsort(-net[members], kind="stable")[:len(members) // 2]]
        best[top] = True
        negative_groups += int(net[top].sum() < 0)
    require(best.sum() == previous[use].sum() and net[best].sum() >= net[previous[use]].sum()
            and net[best].clip(0).sum() >= net[aligned[use]].sum(), "Inconsistent upper bound")
    return dict(net_vs_fixed=interval(paired), forced_groups=int(len(np.unique(group))),
                negative_best_groups=negative_groups, uniform_net=float(net.sum() / 2),
                oracle_half=int(net[best].sum()), oracle_at_most_half=int(net[best].clip(0).sum()))


def run(stage):
    data, train, _, meta = inputs(PUBLIC)
    gates, original, record = select(data, train)
    if stage == "freeze":
        save(LOCK, record)
        print("PASS quota lock", gates.sum(1).tolist(), "all subsets of fixed-half selections")
        return
    require(compare(record, read(LOCK)), "Changed follow-up fit")
    parent = read(PUBLIC / "metrics.json")
    require(parent["target"] == digest(PUBLIC / "target.npz") and
            parent["reference"] == digest(VISUAL / "paired.npz"), "R27 counts changed")
    with np.load(PUBLIC / "target.npz", allow_pickle=False) as archive:
        require(np.array_equal(archive["ids"], data["ids"][~train]), "Target order")
        labels = np.zeros((len(data["owner"]), 14), np.int64)
        labels[~train[data["owner"]]] = archive["counts"]
    with np.load(VISUAL / "paired.npz", allow_pickle=False) as archive:
        full = dict(archive)
    verify_reference(full, meta)
    results = {}
    for part, before in parent["groups"].items():
        subset = (np.asarray(meta["part"]) == part) & ~train
        report = summarize(data, labels, gates, full["hist"][:, 0], subset)
        diag = diagnostics(data, labels, subset, gates[2], original[2])
        require(diag["net_vs_fixed"][0] == report["arms"]["aligned"]["net"][0]
                - before["arms"]["aligned"]["net"][0], "Paired accounting mismatch")
        report["diagnostics"] = diag
        results[part] = report
        print(part, "raw edited pixels", report["edited_pixels"], diag)
        for name in ["unchanged", *ARMS[:3], "shift_median"]:
            stats = report["arms"][name]
            print(name, stats["net"][0], stats["miou"][0])
        print("aligned net vs geometry", report["aligned_minus"]["geometry"]["net"],
              "mIoU vs unchanged", report["aligned_minus"]["unchanged"]["miou"])
    result = dict(groups=results, decisions=digest(LOCK), reference=digest(PUBLIC / "metrics.json"))
    if stage == "score":
        save(REPORT, result)
    else:
        require(compare(result, read(REPORT)), "Follow-up results changed")
    print("PASS abstention", stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score", "verify"])
    run(parser.parse_args().stage)