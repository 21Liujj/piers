"""Audit batch-one CLIP drift against the original prediction lock, without labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image

import round44_cost as cost
from round44_predict import (ARMS, BLOCKS, LOCK, OUT, PROTOCOL, PUBLIC, Outdoor, corrected, digest,
                             fingerprint, inputs, oof, read, require, save)

GRID = PUBLIC / "online_grid.npz"
ONLINE = cost.ONLINE


def extract(tasks):
    import torch
    with torch.no_grad():
        text = cost.OnlineText(torch)
        scores = []
        for row, *_ in tasks:
            require(digest(Path(row["path"])) == row["rgb"], "RGB mismatch")
            with Image.open(row["path"]) as image:
                rgb = np.array(image.convert("RGB"))
            scores.append(text.similarities(torch, rgb)[0])
    return np.stack(scores)


def replay(job):
    rank, sparse, rows = job
    model = Outdoor("s12" if sparse else "d12")
    locked = read(LOCK)["records"]
    records, changes, samples = {}, {}, []
    with model.t.no_grad():
        for step, (row, grid, fit, expected) in enumerate(rows, 1):
            key = row["key"]
            require(digest(Path(row["path"])) == row["rgb"], "RGB drift")
            with Image.open(row["path"]) as image:
                rgb = np.array(image.convert("RGB"))
            word = oof.upsample(grid, key)
            masks = []
            for arm in BLOCKS[sparse][:4:2]:
                scores = cost.quantize(cost.visual_scores(model, rgb, arm))
                masks.extend(corrected(scores, word, fit))
            if sparse:
                masks.append(corrected(scores, word.roll(1024, 1), fit)[1])
                for shift in range(1, 11):
                    masks.append(corrected(scores, word.roll(-shift, 2), fit)[1])
            else:
                base = model.t.from_numpy(oof.prior.posterior(key, expected)).cuda().double().div_(2048)
                masks.extend(corrected(base, word, fit))
            with np.load(OUT / str(sparse) / (key + ".npz"), allow_pickle=False) as archive:
                original = archive["pred"]
            records[key], changes[key] = {}, {}
            for arm, old, new in zip(BLOCKS[sparse], original, masks, strict=True):
                require(fingerprint(old) == locked[key][arm], "Frozen output changed")
                records[key][arm] = fingerprint(new)
                if records[key][arm] != locked[key][arm]:
                    require(arm not in ("000", "010", "001", "011", "D18"), "Visual replay drift: " + key)
                    indices = np.flatnonzero(old != new)
                    changes[key][arm] = [indices.tolist(), new.ravel()[indices].tolist()]
            if rank == 0 and step % 6 == 0:
                sample = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used",
                                                  "--format=csv,noheader,nounits"], text=True)
                samples.append(list(map(int, sample.split(","))))
                print("GPU %, MiB", samples[-1], flush=True)
    return records, changes, samples


def run(stage, workers):
    protocol, tasks = inputs()
    require(protocol == read(PROTOCOL) and read(LOCK)["protocol"] == digest(PROTOCOL), "Changed main run")
    ids = [row[0]["key"] for row in tasks]
    if stage == "grid":
        require(not GRID.exists(), "Grid already frozen")
        values = np.empty((len(ids), 5, 32, 11), dtype=np.float32)
        with ProcessPoolExecutor(4) as executor:
            for rank, result in enumerate(executor.map(extract, [tasks[rank::4] for rank in range(4)])):
                values[rank::4] = result
        cost.clip.nominate(values)
        with GRID.open("xb") as stream:
            np.savez_compressed(stream, ids=ids, sim=values, code=digest(Path(cost.__file__)), lock=digest(LOCK))
        print("PASS", len(ids), "single-image CLIP batches")
        return
    with np.load(GRID, allow_pickle=False) as archive:
        require(archive["ids"].tolist() == ids and archive["lock"].item() == digest(LOCK)
                and archive["code"].item() == digest(Path(cost.__file__)), "Changed online source")
        grids, _ = cost.clip.nominate(archive["sim"])
    grids = (grids - grids.mean(2, keepdims=True)) / grids.std(2, keepdims=True).clip(.001)
    if stage == "freeze":
        require(not ONLINE.exists() and 2 <= workers <= 20 and workers % 2 == 0, "Existing result or invalid workers")
        posterior = read(oof.prior.LOCK)["records"]
        rows = [(task[0], grid, task[3], posterior[key]) for task, grid, key in zip(tasks, grids, ids, strict=True)]
        jobs = [(rank, sparse, rows[rank::workers // 2]) for rank in range(workers // 2) for sparse in (0, 1)]
        records, changes, samples = {key: {} for key in ids}, {key: {} for key in ids}, []
        started = time.monotonic()
        with ProcessPoolExecutor(workers) as executor:
            for future in as_completed([executor.submit(replay, job) for job in jobs]):
                hashes, differences, readings = future.result()
                for key, values in hashes.items():
                    records[key].update(values)
                    changes[key].update(differences[key])
                samples.extend(readings)
                print("checked", sum(map(len, records.values())), flush=True)
        require(all(set(value) == set(ARMS) for value in records.values()), "Missing arm")
        save(ONLINE, dict(code=digest(Path(__file__)), lock=digest(LOCK), grid=digest(GRID), records=records,
                          changes=changes, workers=workers, samples=samples, elapsed_s=time.monotonic() - started))
    audit = read(ONLINE)
    require(audit["lock"] == digest(LOCK) and audit["grid"] == digest(GRID) and audit["code"] == digest(Path(__file__))
            and list(audit["records"]) == ids, "Changed audit")
    original = read(LOCK)["records"]
    for key in ids:
        require(set(audit["records"][key]) == set(ARMS) and set(audit["changes"][key]) ==
                {arm for arm in ARMS if original[key][arm] != audit["records"][key][arm]}, "Inconsistent drift")
    print("PASS batch-one pixel differences", {arm: sum(len(entry[arm][0]) for entry in audit["changes"].values()
                                                        if arm in entry) for arm in ARMS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["grid", "freeze", "verify"])
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    run(args.stage, args.workers)