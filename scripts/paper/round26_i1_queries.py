"""Source-only R26 query decisions, followed by paired target evaluation on CPU."""
import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np

from round9_verify import weights
from round10_presence import RIDGE, predict
from round16_labels import jobs, verify as verify_counts
from round19_i1_domain import inputs, fit_source
from round20_i1_wild import OUT as WILD, compare, counts, interval, manifest, ratio
from round26_query_extract import (CHANNELS, CHECKPOINT, CLASSES, DESIGN, OUT, PUBLIC,
                                   ROOT, TEXT, VISUAL, WEIGHTS, check_old, design,
                                   digest, read, require, save)

SHIFTS = ["shift_" + str(index) for index in range(1, CHANNELS)]
SOURCE = slice(80, 180)
TARGETS = ["geometry", "removal", "shift_median"]


def load(folder):
    plan = design()
    lock = read(folder / "frozen.json")
    require(lock["design"] == DESIGN and lock["views"] == digest(folder / "views.npz")
            and lock["weights"] == WEIGHTS and lock["checkpoint"] == CHECKPOINT
            and lock["code"] == digest(Path(__file__).with_name("round26_query_extract.py")),
            "Frozen feature mismatch")
    with np.load(folder / "views.npz", allow_pickle=False) as archive:
        data = dict(archive)
    area, support, sim = data["area"], data["n"], data["sim"]
    require(data["prompts"].tolist() == TEXT and area.shape == support.shape == (666, CHANNELS)
            and np.all(area.sum(1) == 400 * 2048) and np.all((support >= 0) & (support <= area))
            and np.all((support * 2048 >= 400 * area) & (support <= 400 ** 2))
            and sim.shape == (666, CHANNELS, 2, CHANNELS) and np.max(np.abs(sim)) <= 1.0001
            and data["geom"].shape == (666, CHANNELS, 6) and np.isfinite(data["geom"]).all()
            and np.allclose(data["geom"][:, :, 0], np.log1p(area)), "Malformed R26 views")
    check_old(data, np.arange(666))
    return plan, data


def evidence(sim, support):
    score = sim.astype(np.float64)
    change = score[:, :, 0] - score[:, :, 1]
    specificity = (CHANNELS * change - change.sum(2, keepdims=True)) / (CHANNELS - 1)
    specificity[support == 0] = 0
    own = np.arange(CHANNELS)
    target = score[:, own, :, own].transpose(1, 0, 2).copy()
    score[:, own, :, own] = -np.inf
    margins = target - score.max(3)
    removal = margins[:, :, 0] - margins[:, :, 1]
    removal[support == 0] = 0
    return removal, [specificity[:, own, (own + shift) % CHANNELS] for shift in range(CHANNELS)]


def decisions(folder):
    plan, data = load(folder)
    rows, parts, _, old_area, old_geom, old_margins = inputs()
    keys = [row["key"] for row in rows]
    require(keys == data["ids"][:266].tolist() and np.all(parts[SOURCE] == "dense") and RIDGE == 4,
            "Source order or fit changed")
    _, reference, hist = fit_source(keys, old_area, old_geom, old_margins)
    fit = np.asarray(reference["folds"]) < 3
    train = np.zeros(len(data["ids"]), bool)
    train[SOURCE] = fit
    truth, pred = hist.sum(2), hist.sum(1)
    hits = hist.diagonal(axis1=1, axis2=2)
    source_counts = np.stack([hits, pred - hits, truth - hits], axis=1)
    area = data["area"]
    absent = truth[~fit] == 0
    eligible = absent & (area[SOURCE][~fit] >= 16)
    budget = (20 * int(absent.sum()) - 80 * CHANNELS) // 100
    require(train.sum() == 60 and absent.sum() == 103 and budget == 10
            and np.all(pred <= area[SOURCE]), "Source calibration or support")
    identity = np.broadcast_to(np.eye(CHANNELS), (*area.shape, CHANNELS))
    geom = np.dstack((data["geom"], identity))
    removal, contrasts = evidence(data["sim"], data["n"])
    arms = plan["arms"] + SHIFTS
    gates = [np.ones_like(area, bool)]
    cuts, coefficients = {}, {}
    for arm, extra in zip(arms[1:], [None, None, removal, *contrasts], strict=True):
        if arm == "area":
            value = area
        else:
            features = geom if extra is None else np.dstack((geom, extra))
            _, score, _, beta = predict(features, train, source_counts[fit])
            value = score.round(7)
            coefficients[arm] = beta.tolist()
        bad = np.sort(value[SOURCE][~fit][eligible])[::-1]
        threshold = float(bad[budget]) if budget < len(bad) else -1e30
        gate = (area >= 16) & (value > threshold)
        alarms = int((gate[SOURCE][~fit] & absent).sum())
        require(alarms <= budget and np.isfinite(value).all(), "Calibration constraint")
        cuts[arm] = dict(threshold=threshold, alarms=alarms)
        gates.append(gate)
    gates = np.stack(gates)
    gates.setflags(write=False)
    record = dict(arms=arms, shape=list(gates.shape), packed=np.packbits(gates).tobytes().hex(),
                  design=DESIGN, frozen=digest(folder / "frozen.json"), folds=reference["folds"],
                  negative=int(absent.sum()), budget=budget, cuts=cuts, coefficients=coefficients,
                  code=digest(Path(__file__)), sources={name: digest(Path(__file__).with_name(name + ".py"))
                  for name in ("round10_presence", "round19_i1_domain", "round20_i1_wild")})
    return record, gates, data, hist


def target_counts(data, source_hist):
    _, meta = jobs(VISUAL, Path("."))
    with np.load(VISUAL / "paired.npz", allow_pickle=False) as archive:
        full = dict(archive)
    verify_counts(full, meta)
    syn = full["hist"][:, 0]
    require(np.array_equal(syn[SOURCE], source_hist) and full["ids"].tolist() == data["ids"][:266].tolist(),
            "Source or SynPASS pair mismatch")
    wild_rows = manifest()
    with np.load(WILD / "paired.npz", allow_pickle=False) as archive:
        require(archive["ids"].tolist() == [row["key"] for row in wild_rows] == data["ids"][266:].tolist(),
                "WildPASS pair mismatch")
        wild = counts(archive, wild_rows, data["area"][266:, :11])
    require(np.all(wild.sum(1) <= data["area"][266:]), "WildPASS valid support exceeds prediction")
    return syn, wild


def statistics(hist, gates, arms, truth_rows, channels, height):
    truth = hist.sum(2)[:, truth_rows]
    pred = hist.sum(1)[:, channels]
    hits = hist[:, truth_rows, channels]
    positive = truth > 0
    small = positive & (truth * 1000 <= height * 2048)
    draws = weights(len(hist))
    require(draws.shape[0] == design()["draws"] + 1, "Bootstrap count")
    positives = draws @ positive.sum(1)
    negatives = draws @ (~positive).sum(1)
    tiny = draws @ small.sum(1)
    support = draws @ truth
    series = {}
    for name, active in zip(arms, gates[:, :, channels], strict=True):
        correct = hits * active
        false = draws @ ((pred - hits) * active)
        recall = correct / truth.clip(1)
        alarms = draws @ ((~positive) & active & (pred >= 16)).sum(1)
        series[name] = dict(alarms=alarms, fpr=ratio(alarms, negatives),
            recall=ratio(draws @ recall.sum(1), positives),
            small_recall=ratio(draws @ (recall * small).sum(1), tiny),
            mask_iou=ratio(draws @ correct, support + false).mean(1), fp=false.sum(1))
    series["shift_median"] = {field: np.median([series[arm][field] for arm in SHIFTS], axis=0)
                              for field in series["specificity"]}
    results = {arm: {field: interval(values) for field, values in metrics.items()}
               for arm, metrics in series.items()}
    diff = {arm: {field: interval(values - series[arm][field])
                  for field, values in series["specificity"].items()} for arm in TARGETS}
    return dict(images=len(hist), positive=int(positive.sum()), small=int(small.sum()),
                negative=int((~positive).sum()), arms=results, specificity_minus=diff)


def report(record, gates, data, source_hist):
    syn, wild = target_counts(data, source_hist)
    cohorts = [("wild_new", wild, slice(266, None), [2, 3], [11, 12], 400),
               ("wild_road", wild, slice(266, None), [0, 1], [0, 1], 400),
               ("syn", syn[:80], slice(0, 80), [11, 12], [11, 12], 1024),
               ("replica", syn[180:], slice(180, 266), [11, 12], [11, 12], 1024)]
    results = {}
    for name, hist, subset, rows, channels, height in cohorts:
        active = gates[:, subset]
        block = statistics(hist, active, record["arms"], rows, channels, height)
        block["by_class"] = {CLASSES[channel]: statistics(hist, active, record["arms"], [row], [channel], height)
                             for row, channel in zip(rows, channels)}
        results[name] = block
        print(name, "positives/negatives/small", block["positive"], block["negative"], block["small"])
        for arm in [*design()["arms"], "shift_median"]:
            print(arm, {field: round(values[0], 4) if values[0] is not None else None
                        for field, values in block["arms"][arm].items()})
    primary = results["wild_new"]["specificity_minus"]
    screen = {arm: primary[arm]["alarms"][0] < 0 and primary[arm]["recall"][0] >= 0
              for arm in ("geometry", "shift_median")}
    return dict(groups=results, screen=screen, decisions=digest(PUBLIC / "decisions.json"),
                reference={"r16": digest(VISUAL / "paired.npz"), "r20": digest(WILD / "paired.npz")},
                seed=design()["seed"], draws=design()["draws"])


def run(stage):
    if stage == "freeze":
        record, gates, _, _ = decisions(OUT)
        for name in ("views.npz", "frozen.json", "decisions.json"):
            require(not (PUBLIC / name).exists(), "Existing R26 decision archive")
        for name in ("views.npz", "frozen.json"):
            copyfile(OUT / name, PUBLIC / name)
            require(digest(OUT / name) == digest(PUBLIC / name), "Archive copy mismatch")
        save(PUBLIC / "decisions.json", record)
        print("PASS frozen decisions", gates.shape, "calibration alarms",
              {name: item["alarms"] for name, item in record["cuts"].items()})
        return
    record, gates, data, source_hist = decisions(PUBLIC)
    require(compare(record, read(PUBLIC / "decisions.json")), "Different gates or fit")
    result = report(record, gates, data, source_hist)
    if stage == "score":
        save(PUBLIC / "metrics.json", result)
    else:
        require(compare(result, read(PUBLIC / "metrics.json")), "Different paired results")
    print("PASS", stage, result["screen"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score", "verify"])
    run(parser.parse_args().stage)