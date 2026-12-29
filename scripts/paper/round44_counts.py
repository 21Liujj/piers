"""Score only locked R44 masks on the native full and seam grids, including batch-one drift."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from round16_labels import jobs
from round16_seam import COLS
from round44_online import ONLINE, GRID
from round44_predict import (ARMS, BLOCKS, LOCK, OUT, PROTOCOL, PUBLIC, ROOT, digest, fingerprint,
                             guarded, inputs, oof, read, require)

COUNTS = PUBLIC / "paired.npz"
PAIRS = [("100", "000"), ("110", "010"), ("101", "001"), ("111", "011"),
         ("111", "000"), ("111", "101"), ("111", "110"), ("111", "D18"), ("111", "D18T")]


def collect(job):
    item, frozen, online, changes = job
    key = item[0]
    masks = {}
    for index, names in enumerate(BLOCKS):
        with np.load(OUT / str(index) / (key + ".npz"), allow_pickle=False) as archive:
            masks.update(zip(names, archive["pred"], strict=True))
    require(all(fingerprint(masks[arm]) == frozen[arm] for arm in ARMS), "Mask drift: " + key)
    truth = oof.prior.truth(item)
    rows = np.arange(len(truth)) * 400 // len(truth)
    valid = truth < 13
    region = np.zeros(2048, np.int32)
    region[COLS] = 169
    offset = (truth.astype(np.int32) * 13 + region)[valid]
    actual = truth[valid]
    hist = np.empty((2, len(ARMS), 2, 13, 13), dtype=np.int64)
    areas = np.empty((2, len(ARMS), 13), dtype=np.int64)
    edits = np.empty((2, len(PAIRS), 4), dtype=np.int64)
    native = {}
    for version in range(2):
        for index, arm in enumerate(ARMS):
            mask = masks[arm]
            if version and arm in changes:
                pixels, values = changes[arm]
                require(len(pixels) == len(set(pixels)) == len(values) and min(pixels) >= 0 and max(pixels) < mask.size
                        and min(values) >= 0 and max(values) < 13 and np.all(mask.ravel()[pixels] != values), "Bad patch")
                mask.ravel()[pixels] = values
            if version:
                require(fingerprint(mask) == online[arm], "Online mask drift: " + key)
                if arm not in changes:
                    hist[1, index] = hist[0, index]
                    areas[1, index] = areas[0, index]
                    continue
            areas[version, index] = np.bincount(mask.ravel(), minlength=13)
            pred = mask[rows][valid]
            hist[version, index] = np.bincount(offset + pred, minlength=338).reshape(2, 13, 13)
            if index < 10:
                native[arm] = pred
        for index, (new, old) in enumerate(PAIRS):
            if version and new not in changes and old not in changes:
                edits[1, index] = edits[0, index]
                continue
            changed = native[new] != native[old]
            edits[version, index] = [(masks[new] != masks[old]).sum(), changed.sum(),
                                     (changed & (native[new] == actual)).sum(), (changed & (native[old] == actual)).sum()]
    return hist, areas, edits


def validate(data, meta):
    require(all(np.array_equal(data[name], value) for name, value in meta.items()), "Metadata mismatch")
    regions, areas, edits = data["regions"], data["areas"], data["edits"]
    require(regions.shape == (266, 2, 21, 2, 13, 13) and areas.shape == (266, 2, 21, 13)
            and edits.shape == (266, 2, len(PAIRS), 4) and all(array.dtype == np.int64 and array.min() >= 0
            for array in (regions, areas, edits)) and np.all(areas.sum(-1) == 400 * 2048), "Invalid counts")
    full = regions.sum(3)
    hits = full.trace(axis1=-2, axis2=-1)
    for index, (new, old) in enumerate(PAIRS):
        after, before = ARMS.index(new), ARMS.index(old)
        require(np.array_equal(hits[:, :, after] - hits[:, :, before], edits[:, :, index, 2] - edits[:, :, index, 3]),
                "Net pixel counts")
        if index < 4:
            low = areas[:, :, before] < guarded.MIN_SUPPORT
            require(np.all(areas[:, :, after][low] <= areas[:, :, before][low]), "Low-support expansion")
    with np.load(oof.prior.REFERENCE / "paired.npz", allow_pickle=False) as base, np.load(
            oof.prior.REFERENCE / "seam.npz", allow_pickle=False) as seam, np.load(guarded.COUNTS, allow_pickle=False) as guard:
        require(all(np.array_equal(meta["ids"], archive["ids"]) for archive in (base, seam, guard)), "Anchor ordering")
        for name, anchor in (("full", base["hist"]), ("edge", seam["hist"])):
            matrix = full if name == "full" else regions[:, :, :, 1]
            require(np.all(matrix.sum(-1) == anchor[:, 0].sum(-1)[:, None, None, :]), "Native support drift")
            for arm, ref in (("001", "d12"), ("011", "s12"), ("D18", "d18")):
                require(np.all(matrix[:, :, ARMS.index(arm)] == anchor[:, base["arms"].tolist().index(ref)][:, None]),
                        "Reference confusion mismatch: " + arm)
        require(np.array_equal(full[:, 0, ARMS.index("D18T")], guard["hist"][:, guard["arms"].tolist().index("joint")]),
                "Guarded reference drift")
    for part in ("dense", "syn", "replica"):
        select = np.asarray(meta["part"]) == part
        print(part, int(select.sum()), "valid", int(full[select, 0, 0].sum()), flush=True)


def ledger(stage, workers):
    protocol, _ = inputs()
    frozen, online = read(LOCK), read(ONLINE)
    require(protocol == read(PROTOCOL) and frozen["protocol"] == digest(PROTOCOL) and online["lock"] == digest(LOCK)
            and online["grid"] == digest(GRID), "Unfrozen or changed predictions")
    items, meta = jobs(oof.prior.REFERENCE, ROOT.parent / "data")
    require(list(frozen["records"]) == list(online["records"]) == meta["ids"], "ID mismatch")
    meta.update(arms=ARMS, versions=["frozen", "online"], pairs=PAIRS, regions_order=["interior", "seam"],
                code=digest(Path(__file__)), lock=digest(LOCK), online=digest(ONLINE))
    if stage == "count":
        require(not COUNTS.exists(), "Counts already exist")
        tasks = [(item, frozen["records"][item[0]], online["records"][item[0]], online["changes"][item[0]]) for item in items]
        with ProcessPoolExecutor(workers) as executor:
            regions, areas, edits = [np.stack(results) for results in zip(*executor.map(collect, tasks), strict=True)]
        data = dict(regions=regions, areas=areas, edits=edits, **meta)
        validate(data, meta)
        with COUNTS.open("xb") as stream:
            np.savez_compressed(stream, **data)
    with np.load(COUNTS, allow_pickle=False) as archive:
        data = dict(archive)
    validate(data, meta)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["count", "verify"])
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    ledger(args.stage, args.workers)
    print("PASS paired native counts", digest(COUNTS))