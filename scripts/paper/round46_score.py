"""Paired analysis of selective versus unrestricted and exactly quota-matched propagation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import round46_cost as timing
from round9_verify import interval, weights
from round44_score import iou, pooled
from round46_counts import COUNTS, FIELDS, ledger
from round46_propagate import ARMS, INDEX, PUBLIC, demand, digest, read, require, save

REPORT = PUBLIC / "metrics.json"
MATCHED = ("margin_matched", "near_matched")


def assess(task):
    part, regions, edits, faster = task
    draws = weights(len(regions))
    full = regions.sum(2)
    hits = full.diagonal(axis1=-2, axis2=-1)
    support = full[:, 0].sum(-1)[:, :11]
    positive = support > 0
    denominator = draws @ positive.sum(1)
    predicted = full.sum(-2)[:, :, :11]
    alarms = (~positive[:, None]) & (predicted >= 16)
    recall = hits[:, :, :11] / support[:, None].clip(1)
    classes = iou(draws, full)
    series = dict(miou=classes.mean(2), seam=iou(draws, regions[:, :, 1]).mean(2),
                  interior=iou(draws, regions[:, :, 0]).mean(2),
                  recall=100 * pooled(draws, recall.sum(2)) / denominator[:, None],
                  correct=pooled(draws, hits.sum(2)), fp=pooled(draws, (predicted - hits[:, :, :11]).sum(2)),
                  alarms=pooled(draws, alarms.sum(2)))
    totals = pooled(draws, edits)
    arms = {}
    for name, index in INDEX.items():
        arm = {key: interval(matrix[:, index]) for key, matrix in series.items()}
        arm["iou"] = classes[0, index].tolist()
        arm["query_recall"] = (100 * recall[:, index].sum(0) / positive.sum(0).clip(1)).tolist()
        arm["fp_by_class"] = (predicted[:, index] - hits[:, index, :11]).sum(0).tolist()
        arm["edits_vs_active"] = {field: interval(totals[:, index, column]) for column, field in enumerate(FIELDS)}
        if index >= INDEX["active_spread"]:
            arm["retained_pct"] = interval(100 * totals[:, index, 0] / totals[:, INDEX["active_spread"], 0].clip(1))
            arm["net_per_100_valid_edits"] = interval(100 * (totals[:, index, 2] - totals[:, index, 3]) /
                                                    totals[:, index, 1].clip(1))
        arms[name] = arm
    comparisons = [("robust", arm) for arm in ARMS if arm != "robust"]
    comparisons.extend((arm, "active") for arm in ("active_spread", "full", "donor_only", *MATCHED))
    pairs = {}
    for new, old in comparisons:
        after, before = INDEX[new], INDEX[old]
        changes = {key: interval(matrix[:, after] - matrix[:, before]) for key, matrix in series.items()}
        changes["added"] = interval(draws @ (alarms[:, after] & ~alarms[:, before]).sum(1))
        changes["withdrawn"] = interval(draws @ (~alarms[:, after] & alarms[:, before]).sum(1))
        changes["iou"] = [interval(column) for column in (classes[:, after] - classes[:, before]).T]
        require(changes["added"][0] - changes["withdrawn"][0] == changes["alarms"][0], "Alarm mismatch")
        pairs[new + "-" + old] = changes
    accepted = totals[:, INDEX["robust"]]
    unrestricted = totals[:, INDEX["active_spread"]]
    rejected = unrestricted - accepted
    require(np.all(rejected[:, :5] >= 0) and np.array_equal(rejected[:, 2] - rejected[:, 3],
            series["correct"][:, INDEX["active_spread"]] - series["correct"][:, INDEX["robust"]]), "Rejection accounting")
    rejected_stats = {field: interval(rejected[:, column]) for column, field in enumerate(FIELDS[:5])}
    rejected_stats["net"] = interval(rejected[:, 2] - rejected[:, 3])
    rejected_stats["harmed_reduction_pct"] = interval(100 * rejected[:, 3] / unrestricted[:, 3].clip(1))
    primary = pairs["robust-active"]
    screens = dict(primary=primary["recall"][1] > 0,
                   smaller_gap=abs(pairs["robust-full"]["recall"][0]) < abs(pairs["full-active"]["recall"][0]),
                   nonnegative_miou=primary["miou"][0] >= 0, nonnegative_net=primary["correct"][0] >= 0,
                   no_new_alarms=primary["added"][0] == 0, less_harm=rejected_stats["harmed"][0] > 0, faster=faster)
    screens["joint"] = all(screens.values())
    screens["better_matched_selection"] = all(pairs["robust-" + arm]["correct"][1] > 0 for arm in MATCHED)
    print(part, "vs active recall", primary["recall"], "miou", primary["miou"], "net", primary["correct"], screens, flush=True)
    return dict(images=len(regions), valid=int(full[:, 0].sum()), positive=int(positive.sum()), negative=int((~positive).sum()),
                positives_by_class=positive.sum(0).tolist(), arms=arms, pairs=pairs, rejected=rejected_stats, screens=screens)


def run(stage):
    data = ledger("verify", 1)
    costs = timing.summarize()
    require(demand.oof.compare(costs, read(timing.REPORT)), "Cost ledger drift")
    faster = costs["robust_minus"]["full"]["delta_ms"][2] < 0
    parts = demand.parent.PLAN["cohorts"]
    tasks = [(part, data["regions"][data["part"] == part], data["edits"][data["part"] == part], faster) for part in parts]
    with ProcessPoolExecutor(3) as executor:
        groups = dict(zip(parts, executor.map(assess, tasks), strict=True))
    result = dict(counts=digest(COUNTS), code=digest(Path(__file__)), cost=digest(timing.REPORT),
                  draws=10000, seed=1234, primary="dense/robust-active/recall", groups=groups)
    if stage == "score":
        save(REPORT, result)
    require(demand.oof.compare(result, read(REPORT)), "Changed R46 report")
    print("PASS paired selective propagation", stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score", "verify"))
    run(parser.parse_args().stage)