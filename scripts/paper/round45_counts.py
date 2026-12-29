"""Native R45 confusion, edit and ROI counts, collected only after all predictions are locked."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import round44_counts as reference
from round16_labels import jobs
from round16_seam import COLS
from round45_demand import (ARMS, LOCK, OUT, POLICIES, PUBLIC, ROOT, digest, fingerprint, inputs,
                            oof, read, require, verify, write_mask)

COUNTS = PUBLIC / "paired.npz"
INDEX = {name: index for index, name in enumerate(ARMS)}


def collect(task):
    item, record = task
    with np.load(OUT / (item[0] + ".npz"), allow_pickle=False) as archive:
        pred = archive["pred"]
    require(pred.shape == (len(ARMS), 400, 2048) and [fingerprint(mask) for mask in pred] == record["sha"],
            "Output drift: " + item[0])
    raw, full = pred[:2]
    roi = {name: write_mask(np.asarray(cols)) for name, cols in record["columns"].items()}
    changed = full != raw
    counts = np.asarray(record["counts"])
    coverage = []
    for policy in POLICIES:
        selected = roi[policy]
        require(selected.sum() == 204800 and np.array_equal(pred[INDEX[policy]][~selected], raw[~selected]), "Write leak")
        if policy != "low":
            gated = np.where(selected, pred[INDEX[policy + "_spread"]], raw)
            require(np.array_equal(pred[INDEX[policy]], gated), "Different sparse evidence")
        cells = selected[::80, ::64]
        coverage.append([counts.sum(), counts[cells].sum(), changed.sum(), (changed & selected).sum(),
                         (roi["active"][::80, ::64] & cells).sum()])
    require(np.array_equal(np.where(roi["active"], full, raw), pred[INDEX["full_active"]]), "Wrong full ROI")
    for arm in oof.residual.SHIFTS:
        require(not np.any((pred[INDEX[arm]] != raw) & ~roi["active"]), "Shift write leak")
    gt = oof.prior.truth(item)
    rows = np.arange(len(gt)) * 400 // len(gt)
    valid = gt < 13
    labels = gt[valid]
    region = np.zeros(2048, dtype=np.int32)
    region[COLS] = 169
    offset = (gt.astype(np.int32) * 13 + region)[valid]
    before = raw[rows][valid]
    hist, edits = [], []
    for mask in pred:
        after = mask[rows][valid]
        different = after != before
        hist.append(np.bincount(offset + after, minlength=338).reshape(2, 13, 13))
        edits.append([(mask != raw).sum(), different.sum(), (different & (after == labels)).sum(),
                      (different & (before == labels)).sum()])
    return np.stack(hist), np.asarray(edits), np.asarray(coverage), np.bincount(raw.ravel(), minlength=13)


def validate(data, meta):
    require(all(np.array_equal(data[name], value) for name, value in meta.items()), "Archive metadata drift")
    regions, edits, coverage, areas = [data[name] for name in ("regions", "edits", "coverage", "areas")]
    require(regions.shape == (266, 18, 2, 13, 13) and edits.shape == (266, 18, 4)
            and coverage.shape == (266, 3, 5) and areas.shape == (266, 13)
            and all(values.dtype.kind in "iu" and values.min() >= 0 for values in (regions, edits, coverage, areas)),
            "Invalid counts")
    with np.load(reference.COUNTS, allow_pickle=False) as previous:
        version = previous["versions"].tolist().index("online")
        raw = previous["arms"].tolist().index("011")
        full = previous["arms"].tolist().index("111")
        require(np.array_equal(previous["ids"], meta["ids"]) and np.array_equal(areas, previous["areas"][:, version, raw])
                and np.array_equal(regions[:, :2], previous["regions"][:, version][:, [raw, full]]), "R44 anchor drift")
    hits = regions.sum(2).diagonal(axis1=-2, axis2=-1)
    correct = hits.sum(-1)
    require(np.all(regions.sum(-1) == regions[:, :1].sum(-1)) and np.array_equal(correct - correct[:, :1], edits[:, :, 2] - edits[:, :, 3])
            and np.all(hits <= np.where(areas[:, None] < 16, hits[:, :1], np.inf)), "Support or edit accounting")
    require(np.all(coverage[:, 0, 1] >= coverage[:, 1, 1]) and np.all(coverage[:, 1, 1] >= coverage[:, 2, 1])
            and np.all(coverage[:, :, 1] <= coverage[:, :, 0]) and np.all(coverage[:, :, 3] <= coverage[:, :, 2])
            and np.array_equal(coverage[:, 0, 3], edits[:, INDEX["full_active"], 0]), "ROI accounting")
    require(np.all(edits[:, [INDEX[name] for name in POLICIES], 0] <= coverage[:, :, 1]), "Impossible selected edit")


def ledger(stage, workers):
    spec, _ = inputs()
    records = verify(spec)
    items, meta = jobs(oof.prior.REFERENCE, ROOT.parent / "data")
    require(meta["ids"] == list(records), "R45 order drift")
    meta.update(arms=ARMS, regions_order=["interior", "seam"], policies=POLICIES,
                coverage_columns=["possible", "selected_possible", "full_changes", "selected_changes", "cells_shared_active"],
                edit_columns=["canonical", "valid", "won", "harmed"], code=digest(Path(__file__)), lock=digest(LOCK),
                anchors=digest(reference.COUNTS))
    if stage == "count":
        require(not COUNTS.exists(), "Existing counts")
        with ProcessPoolExecutor(workers) as executor:
            arrays = [np.stack(values) for values in zip(*executor.map(collect, [(item, records[item[0]]) for item in items]), strict=True)]
        data = dict(zip(("regions", "edits", "coverage", "areas"), arrays, strict=True), **meta)
        validate(data, meta)
        with COUNTS.open("xb") as stream:
            np.savez_compressed(stream, **data)
    with np.load(COUNTS, allow_pickle=False) as archive:
        data = dict(archive)
    validate(data, meta)
    print("PASS 266 images and both online R44 anchors", digest(COUNTS))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["count", "verify"])
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    ledger(args.stage, args.workers)