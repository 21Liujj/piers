"""Paired R45 acquisition controls and fixed-mask recall loss decomposition."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import round45_cost as timing
from round9_verify import interval, weights
from round44_score import iou, pooled
from round45_counts import ARMS, COUNTS, INDEX, POLICIES, PUBLIC, digest, ledger, oof, read, require
from round45_demand import parent, save

REPORT = PUBLIC / "metrics.json"
PAIRS = [("active", control) for control in ("uniform", "low", "raw", "full", "word_median")] + [
    ("full", "raw"), ("uniform", "raw"), ("full", "full_active"), ("full_active", "active"),
    ("active_spread", "active"), ("active_spread", "uniform_spread"), ("active_spread", "full"),
    ("active_spread", "raw"), ("uniform_spread", "raw")]


def assess(task):
    part, regions, edits, coverage, areas, faster = task
    draws = weights(len(regions))
    full = regions.sum(2)
    truth = full[:, 0].sum(-1)[:, :11]
    positive = truth > 0
    denominator = draws @ positive.sum(1)
    hits = full.diagonal(axis1=-2, axis2=-1)
    predicted = full.sum(-2)[:, :, :11]
    alarms = (predicted >= 16) & ~positive[:, None]
    recall = hits[:, :, :11] / truth[:, None].clip(1)
    shift = [INDEX[arm] for arm in oof.residual.SHIFTS]
    low = (areas[:, :11] < 16) & positive
    delta = recall - recall[:, :1]
    require(not np.any((delta > 0) & low[:, None]), "Unsupported recall gain")
    per_class = iou(draws, full)
    values = dict(miou=per_class.mean(2), seam=iou(draws, regions[:, :, 1]).mean(2),
                  interior=iou(draws, regions[:, :, 0]).mean(2),
                  recall=100 * pooled(draws, recall.sum(2)) / denominator[:, None],
                  low_pp=100 * pooled(draws, (delta * low[:, None]).sum(2)) / denominator[:, None],
                  high_pp=100 * pooled(draws, (delta * ~low[:, None]).sum(2)) / denominator[:, None],
                  correct=pooled(draws, hits.sum(2)), fp=pooled(draws, (predicted - hits[:, :, :11]).sum(2)),
                  alarms=pooled(draws, alarms.sum(2)),
                  added_vs_raw=pooled(draws, (alarms & ~alarms[:, :1]).sum(2)),
                  withdrawn_vs_raw=pooled(draws, (~alarms & alarms[:, :1]).sum(2)))
    for name, column in zip(("canonical", "valid_edits", "won", "harmed"), edits.transpose(2, 0, 1), strict=True):
        values[name] = pooled(draws, column)
    require(np.allclose(values["recall"] - values["recall"][:, :1], values["low_pp"] + values["high_pp"],
                        atol=1e-9, rtol=0), "Recall split")
    series = {name: {arm: matrix[:, index] for index, arm in enumerate(ARMS)} for name, matrix in values.items()}
    for name, matrix in values.items():
        series[name]["word_median"] = np.median(matrix[:, shift], axis=1)
    arms = {arm: {name: interval(results[arm]) for name, results in series.items()} for arm in (*ARMS, "word_median")}
    for arm, index in INDEX.items():
        arms[arm]["iou"] = per_class[0, index].tolist()
        arms[arm]["per_query_recall"] = (100 * recall[:, index].sum(0) / positive.sum(0).clip(1)).tolist()
        arms[arm]["net_vs_raw"] = interval(values["correct"][:, index] - values["correct"][:, 0])
    differences = {}
    for new, old in PAIRS:
        result = {name: interval(results[new] - results[old]) for name, results in series.items()}
        if old != "word_median":
            before, after = alarms[:, INDEX[old]], alarms[:, INDEX[new]]
            result["added"] = interval(draws @ (after & ~before).sum(1))
            result["withdrawn"] = interval(draws @ (before & ~after).sum(1))
            require(result["added"][0] - result["withdrawn"][0] == result["alarms"][0], "Alarm mismatch")
        differences[new + "-" + old] = result
    totals = pooled(draws, coverage)
    ratios = dict(possible=100 * totals[:, :, 1] / totals[:, :, 0].clip(1),
                  full_edit=100 * totals[:, :, 3] / totals[:, :, 2].clip(1),
                  overlap_active=100 * totals[:, :, 4] / (40 * len(regions)))
    measured = {policy: {name: interval(values[:, index]) for name, values in ratios.items()}
                for index, policy in enumerate(POLICIES)}
    measured["active-uniform"] = {name: interval(values[:, 0] - values[:, 1]) for name, values in ratios.items()}
    recall_pass = {old: differences["active-" + old]["recall"][1] > 0 for old in ("uniform", "low", "raw", "word_median")}
    raw_delta = differences["active-raw"]
    screens = dict(primary=recall_pass["uniform"], recall=recall_pass, nonnegative_miou=raw_delta["miou"][0] >= 0,
                   no_new_alarm=raw_delta["added"][0] == 0, faster=faster)
    screens["joint"] = bool(all(recall_pass.values()) and screens["nonnegative_miou"] and screens["no_new_alarm"] and faster)
    print(part, "active-uniform recall", differences["active-uniform"]["recall"], "vs raw", raw_delta["recall"],
          "mIoU vs raw", raw_delta["miou"], "vs full", differences["active-full"]["miou"], screens, flush=True)
    return dict(images=len(regions), valid=int(full[:, 0].sum()), positive=int(positive.sum()), negative=int((~positive).sum()),
                low_positive=int(low.sum()), positives_by_class=positive.sum(0).tolist(), arms=arms, pairs=differences,
                coverage=measured, screens=screens)


def run(stage):
    data = ledger("verify", 1)
    cost = timing.summarize()
    require(oof.compare(cost, read(timing.REPORT)), "Changed cost report")
    faster = cost["pairs"]["active-full"]["delta_ms"][2] < 0
    tasks = [(part, *[data[name][data["part"] == part] for name in ("regions", "edits", "coverage", "areas")], faster)
             for part in parent.PLAN["cohorts"]]
    with ProcessPoolExecutor(3) as executor:
        groups = dict(zip(parent.PLAN["cohorts"], executor.map(assess, tasks), strict=True))
    report = dict(code=digest(Path(__file__)), counts=digest(COUNTS), cost=digest(timing.REPORT),
                  seed=1234, draws=10000, primary="dense/active-uniform/recall", groups=groups)
    if stage == "score":
        save(REPORT, report)
    require(oof.compare(report, read(REPORT)), "R45 replay drift")
    print("PASS paired demand", stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score", "verify"))
    run(parser.parse_args().stage)