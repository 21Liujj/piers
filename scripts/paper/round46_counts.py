"""Check locked R46 proposals and count paired edits outside the R45 requested cells."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import round45_counts as prior
from round46_propagate import (ARMS, INDEX, LOCK, OUT, PUBLIC, ROOT, demand, digest, fingerprint,
                               inputs, read, require, verify)

COUNTS = PUBLIC / "paired.npz"
FIELDS = ["canonical", "valid", "corrected", "harmed", "wrong_to_wrong", "shared_robust"]


def collect(task):
    item, record, columns = task
    with np.load(OUT / (item[0] + ".npz"), allow_pickle=False) as archive:
        masks = archive["pred"]
    require(masks.shape == (len(ARMS), 400, 2048) and [fingerprint(mask) for mask in masks] == list(record["sha"].values()),
            "R46 mask drift: " + item[0])
    raw, _, active, spread, robust, donor = masks[:6]
    inside = demand.write_mask(np.asarray(columns))
    require(np.array_equal(active, np.where(inside, spread, raw)), "R45 write mask drift")
    proposals = (spread != active)
    require(proposals.sum() == record["proposals"] and (robust != active).sum() == record["robust"]
            and (donor != active).sum() == record["donor_only"] and np.all((robust == active) | (robust == donor)),
            "Certificate nesting")
    pair = 13 * active[proposals].astype(int) + spread[proposals]
    quota = None
    for name in ARMS[4:]:
        output = masks[INDEX[name]]
        require(np.all((output == active) | (output == spread)), "Non-proposed edit")
        count = np.bincount(pair[(output != active)[proposals]], minlength=169)
        if name == "robust":
            quota = count
        if name.endswith("_matched"):
            require(np.array_equal(count, quota), "Unequal class transfer")
    gt = demand.oof.prior.truth(item)
    rows = np.arange(len(gt)) * 400 // len(gt)
    valid = gt < 13
    labels = gt[valid]
    region = np.zeros(2048, np.int32)
    region[prior.COLS] = 169
    offset = (gt.astype(np.int32) * 13 + region)[valid]
    before = active[rows][valid]
    accepted = robust != active
    regions, edits = [], []
    for mask in masks:
        after = mask[rows][valid]
        changed = after != before
        won = changed & (after == labels)
        lost = changed & (before == labels)
        edits.append([(mask != active).sum(), changed.sum(), won.sum(), lost.sum(),
                      (changed & ~won & ~lost).sum(), ((mask != active) & accepted).sum()])
        regions.append(np.bincount(offset + after, minlength=338).reshape(2, 13, 13))
    return np.stack(regions), np.asarray(edits)


def validate(data, meta):
    require(all(np.array_equal(data[name], value) for name, value in meta.items()), "Metadata drift")
    regions, edits = data["regions"], data["edits"]
    require(regions.shape == (266, 8, 2, 13, 13) and edits.shape == (266, 8, len(FIELDS))
            and all(values.min() >= 0 and values.dtype.kind in "iu" for values in (regions, edits)), "Invalid counts")
    with np.load(prior.COUNTS, allow_pickle=False) as base:
        require(np.array_equal(base["ids"], data["ids"]) and np.array_equal(base["gt_sha"], data["gt_sha"])
                and np.array_equal(regions[:, :4], base["regions"][:, [prior.INDEX[arm] for arm in ARMS[:4]]]),
                "R45 native anchors")
    correct = regions.sum(2).trace(axis1=-2, axis2=-1)
    require(np.all(regions.sum(-1) == regions[:, :1].sum(-1)) and np.all(edits[:, :, 1] == edits[:, :, 2:5].sum(2))
            and np.array_equal(correct - correct[:, INDEX["active"], None], edits[:, :, 2] - edits[:, :, 3]),
            "Native support or edits")
    require(np.all(edits[:, 4:5, :5] <= edits[:, 5:6, :5]) and np.all(edits[:, 4:, :5] <= edits[:, 3:4, :5])
            and np.all(edits[:, 6:, 0] == edits[:, 4:5, 0]), "Non-nested decisions or unequal quotas")


def ledger(stage, workers):
    spec, tasks = inputs()
    records = verify(spec)
    items, meta = prior.jobs(demand.oof.prior.REFERENCE, ROOT.parent / "data")
    require(meta["ids"] == list(records), "ID order changed")
    meta.update(arms=ARMS, regions_order=["interior", "seam"], versus="active", fields=FIELDS,
                lock=digest(LOCK), code=digest(Path(__file__)), anchors=digest(prior.COUNTS))
    if stage == "count":
        require(not COUNTS.exists(), "Existing R46 counts")
        jobs = [(item, records[item[0]], task[2]["columns"]["active"]) for item, task in zip(items, tasks, strict=True)]
        with ProcessPoolExecutor(workers) as executor:
            regions, edits = [np.stack(values) for values in zip(*executor.map(collect, jobs), strict=True)]
        data = dict(regions=regions, edits=edits, **meta)
        validate(data, meta)
        with COUNTS.open("xb") as stream:
            np.savez_compressed(stream, **data)
    with np.load(COUNTS, allow_pickle=False) as archive:
        data = dict(archive)
    validate(data, meta)
    print("PASS paired R46 counts", digest(COUNTS))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("count", "verify"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    ledger(args.stage, args.workers)