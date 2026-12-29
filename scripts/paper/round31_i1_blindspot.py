"""Conditional text localization where d18 predicts no requested-class pixels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from round9_verify import weights
from round10_presence import fit, RIDGE
from round20_i1_wild import compare, interval
from round28_i1_grid import cell_counts, load, PUBLIC as GRID
from round29_proposals import ROOT, original, read, digest, require, save

OUT = ROOT / "results/round31/i1_blindspot"
DESIGN = "bcfbadab7fe056e08c27475bde6e5a3bd4a003a615a24d2aaabdeeca43542d32"
SHIFTS = ["shift_" + str(index) for index in range(1, 11)]
ARMS = ["neighbor", "semantic", "rgb", "joint", "half_turn", *SHIFTS]
CONTROLS = ["semantic", "uniform", "half_turn", "shift_median"]
FEATURES = OUT / "source.npz"
LOCK = OUT / "decisions.json"
REPORT = OUT / "metrics.json"


def area_counts(item):
    pred = original(item[0], item[1][0])
    cells = np.arange(400)[:, None] // 80 * 32 + np.arange(2048) // 64
    return np.bincount((cells * 13 + pred).ravel(), minlength=160 * 13).reshape(5, 32, 13)


def source_features(items, train, workers):
    require(not FEATURES.exists() and not LOCK.exists(), "Existing source features")
    with ProcessPoolExecutor(workers) as pool:
        area = np.stack(list(pool.map(area_counts, items)))
        records = list(pool.map(cell_counts, [item for item, used in zip(items, train) if used]))
    missing, check = (np.stack(group) for group in zip(*records))
    require(np.array_equal(check, area[train, :, :, :11]), "Source cell support")
    with FEATURES.open("xb") as stream:
        np.savez_compressed(stream, area=area, missing=missing, ids=[item[0] for item in items], train=train)


def neighborhood(fractions):
    padded = np.pad(fractions, ((0, 0), (1, 1), (0, 0), (0, 0)), mode="edge")
    neighbors = [np.roll(padded[:, start:start+5], step, axis=2)
                 for start in range(3) for step in (-1, 0, 1) if (start, step) != (1, 0)]
    return np.mean(neighbors, axis=0)


def eligible_cells(area):
    empty = area[..., :11] == 0
    return empty & (empty.sum(2, keepdims=True) >= 2)


def nominate(scores, area, train, missing):
    fractions = area / (80 * 64)
    context = neighborhood(fractions)
    band = np.broadcast_to(np.eye(5)[None, :, None], (*area.shape[:3], 5))
    geo = np.concatenate([fractions, context, band], axis=3)
    words = (scores - scores.mean(2, keepdims=True)) / scores.std(2, keepdims=True).clip(.001)
    eligible = eligible_cells(area)
    chosen = np.zeros((len(ARMS), int((~train).sum()), 5, 11), np.uint8)
    models = []
    for channel in range(11):
        valid = eligible[..., channel]
        support = np.log1p(area[..., channel].sum((1, 2)))
        common = np.concatenate([geo, np.broadcast_to(support[:, None, None, None], (*valid.shape, 1))], axis=3)
        target = (missing[..., channel][valid[train]] >= 16).astype(float)
        require(0 < target.sum() < len(target), "No source contrast for " + str(channel))
        model = dict(rows=len(target), positive=int(target.sum()), fits={})
        def regression(name, evidence=None):
            features = common if evidence is None else np.concatenate([common, evidence[..., None]], axis=3)
            source = features[train][valid[train]]
            mean, scale = source.mean(0), source.std(0).clip(.001)
            design = np.column_stack([np.ones(len(source)), (source - mean) / scale])
            beta = fit(design, target)
            model["fits"][name] = dict(beta=beta.tolist(), mean=mean.tolist(), scale=scale.tolist())
            return beta[0] + ((features[~train] - mean) / scale) @ beta[1:]
        maps = [context[~train, :, :, channel], regression("semantic"), words[~train, :, :, channel],
                regression("joint", words[..., channel]), regression("half_turn", np.roll(words[..., channel], 16, axis=2))]
        maps.extend(regression(name, words[..., (channel + offset) % 11])
                    for offset, name in enumerate(SHIFTS, 1))
        stack = np.stack(maps)
        require(np.isfinite(stack).all(), "Invalid rank")
        candidates = valid[~train]
        selected = np.where(candidates[None], stack, -np.inf).argmax(3)
        chosen[:, :, :, channel] = np.where(candidates.any(2), selected, 255)
        models.append(model)
    scheduled = eligible[~train].any(2)
    require(np.all((chosen != 255) == scheduled[None]), "Different nomination counts")
    for arm in chosen:
        valid = np.take_along_axis(eligible[~train], np.minimum(arm, 31)[:, :, None, :], axis=2).squeeze(2)
        require(np.all(valid[scheduled]), "Nonempty semantic location selected")
    return chosen, models


def macro(hits, totals, draws):
    denom = draws @ totals.sum(1)
    numer = draws @ hits.sum(1)
    valid = denom > 0
    require(valid.any(1).all() and np.all(numer <= denom + 1e-6), "Invalid supported hit counts")
    return (100 * numer / denom.clip(1)).sum(1) / valid.sum(1)


def evaluate(area, missing, chosen, threshold):
    eligible = eligible_cells(area)
    counts = eligible.sum(2)
    total = (eligible * missing).sum(2)
    targets = (eligible & (missing >= threshold)).sum(2)
    available = targets > 0
    no_prediction = (area[..., :11].sum((1, 2)) == 0) & (missing.sum((1, 2)) > 0)
    draws = weights(len(area))
    budget = draws @ (counts > 0).sum((1, 2))
    hits = {"uniform": (targets / counts.clip(1), total / counts.clip(1))}
    for name, selected in zip(ARMS, chosen, strict=True):
        pixels = np.take_along_axis(missing, np.minimum(selected, 31)[:, :, None, :], axis=2).squeeze(2)
        pixels[selected == 255] = 0
        hits[name] = (pixels >= threshold, pixels)
    series, details = {}, {}
    for name, (success, pixels) in hits.items():
        series[name] = dict(hit=macro(success, available, draws), capture=macro(pixels, total, draws),
                            precision=100 * (draws @ success.sum((1, 2))) / budget)
        details[name] = dict(hits=success.sum((0, 1)).tolist(), pixels=pixels.sum((0, 1)).tolist())
        if name != "uniform":
            details[name]["whole_missing_hits"] = int((no_prediction & (pixels.sum(1) > 0)).sum())
    series["shift_median"] = {field: np.median([series[name][field] for name in SHIFTS], axis=0)
                              for field in series["joint"]}
    results = {name: {field: interval(values) for field, values in entry.items()} for name, entry in series.items()}
    differences = {name: {field: interval(vector - series[name][field])
                          for field, vector in series["joint"].items()} for name in [*CONTROLS, "rgb", "neighbor"]}
    return dict(images=len(area), scheduled=int(budget[0]), available=available.sum((0, 1)).tolist(),
                missed=total.sum((0, 1)).tolist(), whole_missing=int(no_prediction.sum()),
                metrics=results, totals=details, joint_minus=differences)


def run(stage, workers):
    require(digest(OUT / "design.json") == DESIGN and RIDGE == 4, "Changed R31 design")
    scores, _, data, train, items, meta = load(GRID)
    if stage == "freeze":
        source_features(items, train, workers)
    with np.load(FEATURES, allow_pickle=False) as archive:
        require(np.array_equal(archive["ids"], data["ids"]) and np.array_equal(archive["train"], train),
                "Different source order")
        area, source = archive["area"], archive["missing"]
    require(np.all(area.sum(3) == 80 * 64) and source.shape == (60, 5, 32, 11), "Malformed source cells")
    chosen, models = nominate(scores, area, train, source)
    record = dict(features=digest(FEATURES), grid=digest(GRID / "grid.npz"), design=DESIGN,
                  code=digest(Path(__file__)), arms=ARMS, shape=list(chosen.shape), picks=chosen.tobytes().hex(),
                  models=models, classes=read(GRID / "metrics.json")["classes"])
    if stage == "freeze":
        save(LOCK, record)
        print("PASS frozen", chosen.shape, "scheduled per arm", (chosen != 255).sum((1, 2, 3)).tolist(),
              "source positive counts", [model["positive"] for model in models])
        return
    require(compare(record, read(LOCK)), "R31 rankings changed")
    path = GRID / "cells.npz"
    require(digest(path) == read(GRID / "metrics.json")["cells"], "Changed evaluation counts")
    with np.load(path, allow_pickle=False) as archive:
        require(np.array_equal(archive["ids"], data["ids"][~train]) and
                np.array_equal(archive["area"], area[~train, :, :, :11]), "R28 support differs")
        missing = archive["missed"]
    groups = {}
    for part in ("dense", "syn", "replica"):
        subset = np.asarray(meta["part"])[~train] == part
        report = evaluate(area[~train][subset], missing[subset], chosen[:, subset], 16 if part == "dense" else 41)
        groups[part] = report
        print(part, report["scheduled"], "retrievable", sum(report["available"]), "whole misses", report["whole_missing"])
        for arm in ["joint", *CONTROLS, "rgb", "neighbor"]:
            print(arm, {name: round(values[0], 4) for name, values in report["metrics"][arm].items()},
                  report["totals"].get(arm, {}).get("whole_missing_hits"))
        print("joint minus", {name: np.round(values["hit"], 4).tolist()
                              for name, values in report["joint_minus"].items()})
    passed = all(groups["dense"]["joint_minus"][name]["hit"][1] > 0 for name in CONTROLS)
    result = dict(groups=groups, screen=passed, decisions=digest(LOCK), evaluation=digest(path),
                  seed=1234, draws=10000)
    if stage == "score":
        save(REPORT, result)
    else:
        require(compare(result, read(REPORT)), "R31 replay mismatch")
    print("PASS", stage, "positive screen", passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score", "verify"])
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.stage, args.workers)