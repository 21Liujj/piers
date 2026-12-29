"""Paired R44 factorial, support-transition and transfer analysis on frozen counts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from round44_counts import ARMS, COUNTS, PAIRS, PUBLIC, digest, guarded, ledger, oof, read, require
from round44_predict import PLAN, joint, save
from round9_verify import interval, weights

REPORT = PUBLIC / "metrics.json"
INDEX = {arm: index for index, arm in enumerate(ARMS)}
EFFECTS = joint.contrasts(PLAN["arms"])
TEXT_PAIRS = PAIRS[:4]


def pooled(draws, values):
    return (draws @ values.reshape(len(values), -1)).reshape((len(draws), *values.shape[1:]))


def iou(draws, hist):
    hits = hist.diagonal(axis1=-2, axis2=-1)
    union = hist.sum(-1) + hist.sum(-2) - hits
    return 100 * pooled(draws, hits) / pooled(draws, union).clip(1)


def eligibility(draws, areas, truth, recall):
    positive = truth > 0
    denominator = draws @ positive.sum(1)
    groups, terms, results = {}, {}, {}
    for new, old in TEXT_PAIRS:
        active = areas[:, INDEX[old], :11] >= guarded.MIN_SUPPORT
        delta = recall[:, INDEX[new]] - recall[:, INDEX[old]]
        require(np.all(delta[~active] <= 0), "Positive recall gain on a vetoed class")
        bound = (1 - recall[:, INDEX[old]]) * positive * active
        require(np.all(delta <= bound + 1e-12), "Recall bound failed")
        low = positive & ~active
        groups[old], terms[old] = active, delta
        results[new + "-" + old] = dict(low_positive=int(low.sum()), low_harmed=int((low & (delta < 0)).sum()),
            low_pp=interval(100 * (draws @ (delta * low).sum(1)) / denominator),
            high_pp=interval(100 * (draws @ (delta * active).sum(1)) / denominator),
            ceiling_pp=interval(100 * (draws @ bound.sum(1)) / denominator))
    for before, after in (("000", "010"), ("001", "011"), ("000", "001"), ("010", "011")):
        transition = 2 * groups[before].astype(int) + groups[after]
        difference = terms[after] - terms[before]
        total = 100 * (draws @ difference.sum(1)) / denominator
        strata = {}
        combined = np.zeros_like(total)
        for index, label in enumerate(("neither", "opened", "closed", "both")):
            mask = (transition == index) & positive
            contribution = 100 * (draws @ (mask * difference).sum(1)) / denominator
            strata[label] = dict(positive=int(mask.sum()), pp=interval(contribution))
            combined += contribution
        require(np.allclose(total, combined, atol=1e-10, rtol=0), "Support decomposition")
        results[before + "_to_" + after] = dict(interaction=interval(total), strata=strata)
    return results


def summarize(task):
    part, version, regions, areas, edits = task
    draws = weights(len(areas))
    full = regions.sum(2)
    truth = full[:, 0].sum(2)[:, :11]
    positive = truth > 0
    hits = full.diagonal(axis1=-2, axis2=-1)
    predicted = full.sum(-2)[:, :, :11]
    alarm = (predicted >= 16) & ~positive[:, None]
    recall = hits[:, :, :11] / truth[:, None].clip(1)
    marginal = draws @ positive.sum(1)
    by_class = iou(draws, full)
    series = dict(miou=by_class.mean(2), recall=100 * pooled(draws, recall.sum(2)) / marginal[:, None],
                  seam=iou(draws, regions[:, :, 1]).mean(2), interior=iou(draws, regions[:, :, 0]).mean(2),
                  correct=pooled(draws, hits.sum(2)), fp=pooled(draws, (predicted - hits[:, :, :11]).sum(2)),
                  alarms=pooled(draws, alarm.sum(2)))
    series["seam_minus_interior"] = series["seam"] - series["interior"]
    stats = {}
    for arm, index in INDEX.items():
        stats[arm] = {name: interval(values[:, index]) for name, values in series.items()}
        stats[arm]["iou"] = by_class[0, index].tolist()
        stats[arm]["query_recall"] = (100 * recall[:, index].sum(0) / positive.sum(0).clip(1)).tolist()
        stats[arm]["fp_by_class"] = (predicted[:, index] - hits[:, index, :11]).sum(0).tolist()
    pairs = {}
    for index, (new, old) in enumerate(PAIRS):
        after, before = INDEX[new], INDEX[old]
        pair = {name: interval(values[:, after] - values[:, before]) for name, values in series.items()}
        pair["iou"] = [interval(column) for column in (by_class[:, after] - by_class[:, before]).T]
        pair["added"] = interval(draws @ (alarm[:, after] & ~alarm[:, before]).sum(1))
        pair["withdrawn"] = interval(draws @ (alarm[:, before] & ~alarm[:, after]).sum(1))
        pair["edits"] = {label: interval(draws @ column) for label, column in zip(
            ("canonical", "valid", "won", "harmed"), edits[:, index].T, strict=True)}
        require(pair["alarms"][0] == pair["added"][0] - pair["withdrawn"][0], "Alarm bookkeeping")
        pairs[new + "-" + old] = pair
    differences = {"raw": pairs["111-011"]}
    for label, controls in (("half_turn", ["half_turn"]), ("shift_median", oof.residual.SHIFTS)):
        columns = [INDEX[arm] for arm in controls]
        differences[label] = {name: interval(values[:, INDEX["111"]] - np.median(values[:, columns], axis=1))
                              for name, values in series.items()}
    screens = guarded.screens(dict(joint_minus=differences, arms={"joint": {"newly_alarmed": pairs["111-011"]["added"][0]}}))
    screens["matched_improvement"] = pairs["111-000"]["miou"][1] > 0
    screens["historical_improvement"] = pairs["111-D18"]["miou"][1] > 0
    effects = {}
    for name, values in series.items():
        vectors = {key: values[:, :8] @ coefficients for key, coefficients in EFFECTS.items()}
        require(np.allclose(vectors["I1:I2:I3"], values[:, 7] - values[:, 6] - values[:, 5] + values[:, 4]
                            - values[:, 3] + values[:, 2] + values[:, 1] - values[:, 0], atol=1e-9, rtol=0), "Triple contrast")
        effects[name] = {key: interval(vector) for key, vector in vectors.items()}
    support = eligibility(draws, areas, truth, recall)
    for name, change in support.items():
        if "low_pp" in change:
            require(abs(change["low_pp"][0] + change["high_pp"][0] - pairs[name]["recall"][0]) < 1e-9,
                    "Recall decomposition")
    print(part, version, "111-000", pairs["111-000"]["miou"], "111-011", pairs["111-011"]["miou"],
          "111-D18", pairs["111-D18"]["miou"], "recall", pairs["111-011"]["recall"], screens, flush=True)
    return dict(images=len(full), valid=int(full[:, 0].sum()), positive=int(positive.sum()), negative=int((~positive).sum()),
                positives_per_class=positive.sum(0).tolist(), arms=stats, pairs=pairs,
                controls={name: entry for name, entry in differences.items() if name != "raw"},
                effects=effects, support=support, screens=screens)


def run(stage):
    data = ledger("verify", 1)
    tasks = [(part, version, *[data[name][data["part"] == part, index] for name in ("regions", "areas", "edits")])
             for index, version in enumerate(data["versions"].tolist()) for part in PLAN["cohorts"]]
    results = {version: {} for version in data["versions"].tolist()}
    with ProcessPoolExecutor(6) as executor:
        for task, result in zip(tasks, executor.map(summarize, tasks), strict=True):
            results[task[1]][task[0]] = result
    report = dict(counts=digest(COUNTS), code=digest(Path(__file__)), statistics=PLAN["statistics"],
                  primary="frozen/dense/111-000/miou", versions=results)
    if stage == "score":
        save(REPORT, report)
    require(oof.compare(report, read(REPORT)), "R44 replay drift")
    print("PASS R44 paired analysis", stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["score", "verify"])
    run(parser.parse_args().stage)