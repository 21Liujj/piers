"""Exploratory equal-area second nominations on the R28 frozen cells. No mask edits."""
import argparse
from pathlib import Path

import numpy as np

from round28_i1_grid import PUBLIC, digest, load, local, macro, read, require, save

DESIGN = "4656b10687cfe99f20be92059c565a006e3f6b26462ca14975297dabbd1baf94"
REPORT = PUBLIC / "pair_metrics.json"


def second(values, first):
    remaining = np.arange(32)[None, None, :, None] != first[:, :, None, :]
    pick = np.where(remaining, values, -np.inf).argmax(2)
    require(np.all(first != pick), "Repeated nomination")
    return pick


def gather(missed, choices):
    return np.take_along_axis(missed, choices[:, :, None, :], axis=2).squeeze(2)


def assess(scores, area, missed):
    draws = local.weights(len(area))
    semantic = area.argmax(2)
    text = scores.argmax(2)
    first = gather(missed, semantic)
    available = missed.sum(2)
    total = draws @ available.sum(1)
    aligned = second(scores, semantic)
    alternative = second(area, semantic)
    estimates = dict(mixed=first + gather(missed, aligned),
                     semantic=first + gather(missed, alternative),
                     text=gather(missed, text) + gather(missed, second(scores, text)),
                     uniform_second=first + (available - first) / 31,
                     half_turn=first + gather(missed, second(np.roll(scores, 16, axis=2), semantic)))
    for shift, name in enumerate(local.SHIFTS, 1):
        wrong = np.roll(scores, -shift, axis=3)
        estimates[name] = first + gather(missed, second(wrong, semantic))
    require(all((values <= available).all() for values in estimates.values()), "Double-counted pixels")
    series = {name: macro(values.sum(1), total, draws) for name, values in estimates.items()}
    series["shift_median"] = np.median([series[name] for name in local.SHIFTS], axis=0)
    controls = ("semantic", "text", "uniform_second", "half_turn", "shift_median")
    differences = {name: local.interval(series["mixed"] - series[name]) for name in controls}
    sizes = np.sort(area, axis=2)
    unique_two = (sizes[:, :, -1] > sizes[:, :, -2]) & (sizes[:, :, -2] > sizes[:, :, -3])
    supported = area.sum((1, 2))[:, None, :] > 0
    sensitivity = {}
    for name, mask in (("positive_area_image", supported), ("unique_top_two_band", unique_two)):
        restricted = draws @ (available * mask).sum(1)
        coverage = {arm: macro((estimates[arm] * mask).sum(1), restricted, draws)
                    for arm in ("mixed", "semantic")}
        sensitivity[name] = dict(bands=int(np.broadcast_to(mask, available.shape).sum()),
            missed=restricted[0].astype(int).tolist(), mixed=local.interval(coverage["mixed"]),
            semantic=local.interval(coverage["semantic"]),
            difference=local.interval(coverage["mixed"] - coverage["semantic"]))
    return dict(images=len(area), bands=semantic.size, zero_bands=int((area.sum(2) == 0).sum()),
                overlap=int((semantic == text).sum()), sensitivity=sensitivity,
                macro={name: local.interval(values) for name, values in series.items()},
                mixed_minus=differences)


def run(verify):
    require(digest(PUBLIC / "pair_design.json") == DESIGN, "Changed follow-up design")
    prior = read(PUBLIC / "metrics.json")
    scores, _, data, train, _, meta = load(PUBLIC)
    path = PUBLIC / "cells.npz"
    require(prior["cells"] == digest(path), "Changed R28 counts")
    with np.load(path, allow_pickle=False) as archive:
        require(np.array_equal(archive["ids"], data["ids"][~train]), "R28 image order")
        area, missed = archive["area"], archive["missed"]
    groups = {}
    for part, old in prior["groups"].items():
        subset = np.asarray(meta["part"])[~train] == part
        require(missed[subset].sum((0, 1, 2)).tolist() == old["localization"]["missed"], "Wrong split")
        result = assess(scores[~train][subset], area[subset], missed[subset])
        groups[part] = result
        print(part, "mixed", result["macro"]["mixed"], "differences", result["mixed_minus"])
        for name, stats in result["sensitivity"].items():
            print(name, stats["bands"], stats["difference"])
    report = dict(groups=groups, design=DESIGN, code=digest(Path(__file__)),
                  reference=digest(PUBLIC / "metrics.json"), exploratory=True)
    if verify:
        require(local.compare(report, read(REPORT)), "Changed paired nominations")
    else:
        save(REPORT, report)
    print("PASS two distinct nominations per query and band")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["score", "verify"])
    run(parser.parse_args().stage == "verify")