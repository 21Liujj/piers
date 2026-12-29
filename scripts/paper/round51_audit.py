"""R51. Audit matched strata, coverage, grouped risk and decision gates from public records."""
import argparse
import json
from pathlib import Path

import numpy as np

import round51_predict as pred
from round51_score import COUNTS, REPORT, PARTS, MODES, ARMS, INDEX
from round11_active import digest, read, require
from round9_verify import weights, interval
from round50_decompose import compare

OUTPUT = pred.PUBLIC / "audit.json"
CANDIDATES = ["top128", "grid128", *pred.FACTORS, "matched", "guard"]


def selection(records, keys):
    w = weights(len(keys)) / len(keys)
    stats = np.array([records[k]["diagnostics"] for k in keys])
    check = np.array([records[k]["match"] for k in keys])
    require(check.shape == (len(keys), 8, 4) and np.max(check[:, :, 3]) == 0, "Matching failed")
    observed = {}
    for arm in ARMS[:-1]:
        values = stats[:, INDEX[arm]]
        observed[arm] = {field: interval(w @ x) for field, x in zip(pred.prev.FIELDS, values.T, strict=True)}
    diag = {name: interval(w @ x) for name, x in zip(pred.MATCH, check.mean(1).T, strict=True)}
    diff = stats[:, INDEX["tile128"]] - stats[:, INDEX["matched"]]
    observed_delta = {name: interval(w @ x) for name, x in zip(pred.prev.FIELDS, diff.T, strict=True)}
    return dict(arms=observed, histories=8*len(keys), max_abs_delta=float(check[:, :, 2].max()),
                no_replacements=int((check[:, :, 0] == 0).sum()), within_matched=diag,
                tile_minus_matched_realized=observed_delta)


def decisions(hist, canonical, keys, summary):
    truth = hist[:, 0].sum(-1)[:, :11]
    predicted = hist.sum(-2)[:, :, :11]
    base = predicted[:, INDEX["ca128"]]
    absent = truth == 0
    before = (base >= 16) & absent
    guard = predicted[:, INDEX["guard"]]
    # A destination with insufficient canonical support cannot expand anywhere.
    under = canonical[:, INDEX["ca128"], :11] < 16
    require(np.all(guard[under] <= base[under]), "Unsupported expansion")
    output = {}
    for arm in CANDIDATES:
        current = predicted[:, INDEX[arm]]
        after = (current >= 16) & absent
        added = after & ~before
        dropped = before & ~after
        delta = (current - base) * absent
        s = summary["pairs"][arm + "-ca128"]
        require(s["added"][0] == added.sum() and s["withdrawn"][0] == dropped.sum()
                and s["fp_absent"][0] == delta.sum(), "Risk mismatch")
        checks = dict(miou_lower_positive=bool(s["miou"][1] > 0),
                      recall_point_nondecreasing=bool(s["recall"][0] >= 0),
                      no_new_alarms=not added.any(), absent_area_nonincreasing=bool(delta.sum() <= 0))
        output[arm] = dict(criteria=checks, passed=all(checks.values()),
                           growth=int(delta.clip(0).sum()), shrinkage=int((-delta).clip(0).sum()),
                           per_class=delta.sum(0).tolist(), added_by_class=added.sum(0).tolist(),
                           withdrawn_by_class=dropped.sum(0).tolist())
        if arm in ("tile128", "guard"):
            output[arm]["added_examples"] = [
                dict(key=keys[i], channel=int(j), previous_valid=int(base[i, j]), new_valid=int(current[i, j]),
                     previous_canonical=int(canonical[i, INDEX["ca128"], j])) for i, j in zip(*np.where(added))]
    return output


def calculate():
    pred.verify()
    metrics = read(REPORT)
    records = read(pred.LOCK)["records"]
    require(metrics["counts"] == digest(COUNTS) and metrics["lock"] == digest(pred.LOCK), "Archive drift")
    with np.load(COUNTS, allow_pickle=False) as src:
        data = dict(src)
    require(data["ids"].tolist() == list(records) and data["arms"].tolist() == ARMS
            and data["lock"].item() == digest(pred.LOCK), "Order changed")
    result = dict(code=digest(Path(__file__)), counts=digest(COUNTS), metrics=digest(REPORT),
                  lock=digest(pred.LOCK), classes=data["classes"].tolist(),
                  interpretation="Paired by image. Selection averages 8 historical windows per image. "
                  "Matched-residual sign is matched minus tile winners on the same matched history, "
                  "whereas realized differences compare two complete policies in tile minus matched order. "
                  "Alarms and areas use native valid pixels, growth and shrinkage are nonnegative sums "
                  "over absent pairs. Decision criteria apply to each arm vs ca128, not an adoption test.")
    for part in PARTS:
        subset = data["part"] == part
        keys = data["ids"][subset].tolist()
        entry = dict(selection=selection(records, keys))
        for mode, name in enumerate(MODES):
            hist = data["regions"][subset, :, mode].sum(2)
            entry[name] = decisions(hist, data["areas"][subset, :, mode], keys, metrics[part][name])
        result[part] = entry
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("compute", "verify"))
    args = parser.parse_args()
    summary = calculate()
    if args.stage == "compute":
        with OUTPUT.open("x", encoding="utf-8") as f:
            json.dump(summary, f, allow_nan=False, separators=(",", ":"))
            f.write("\n")
    require(compare(summary, read(OUTPUT)), "Audit drift")
    for part in PARTS:
        for mode in MODES:
            print("PASS", args.stage, part, mode, [a for a, x in summary[part][mode].items() if x["passed"]])
