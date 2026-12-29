"""Fixed-budget outdoor controls for spatial coverage and circular observation."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
import subprocess
import time

import numpy as np

from round16_visual import (ARMS as PRIOR, CHECKPOINT, Outdoor, ROOT, digest,
                manifest, read, require, save, spec, trace)

OUT = ROOT / "runs/round25/visual"
REF = ROOT / "results/round16/visual"
ARMS = {"s12": ("original", 0), "edge": ("high", 0), "context": ("low", 0),
    "center": ("original", 85), "first": ("original", 256), "joint": ("low", 85)}


def covered_indices(uncertainty, rare, context):
    import torch

    score = uncertainty.float().reshape(4096)
    mask = rare.reshape(4096) > 0
    protected = score.masked_fill(~mask, -torch.inf).topk(19).indices
    selected = torch.zeros_like(mask)
    selected[protected] = mask[protected]
    cells = score.reshape(8, 8, 8, 8).transpose(1, 2).reshape(64, 64)
    local = cells.argmin(1) if context else cells.argmax(1)
    tile = torch.arange(64, device=score.device)
    anchors = (tile // 8 * 8 + local // 8) * 64 + tile % 8 * 8 + local % 8
    occupied = selected.reshape(8, 8, 8, 8).transpose(1, 2).reshape(64, 64).any(1)
    selected[anchors] = selected[anchors] | ~occupied
    return score.masked_fill(selected, torch.inf).topk(128).indices.sort().values


class Trial(Outdoor):
    def __init__(self):
        super().__init__("s12")
        retriever = self.bank.sparse_retriever
        self.original = retriever._class_aware_selection
        retriever._class_aware_selection = self.select
        self.columns = self.col

    def select(self, memory_tokens, rare_class_mask_hw, quota, rare_reserve_ratio=0.15,
               base_score=None):
        require(quota == 128 and int(quota * rare_reserve_ratio) == 19
                and base_score is not None and len(memory_tokens) == 4096, "Unexpected selection")
        if self.rule == "original":
            indices, mismatch = self.original(memory_tokens, rare_class_mask_hw, quota,
                                              rare_reserve_ratio, base_score)
            require(not mismatch, "Missing pseudo-classes")
        else:
            indices = covered_indices(base_score, rare_class_mask_hw, self.rule == "low")
        self.chosen.append(indices)
        return indices, False

    def run(self, path, arm):
        self.rule, shift = ARMS[arm]
        self.chosen = []
        self.col = self.columns + 2 * shift
        pred = np.roll(self.predict(path), shift, axis=1)
        require(len(self.chosen) == 8, "Expected eight unique history blocks")
        indices = self.t.stack(self.chosen).cpu().numpy()
        require(indices.shape == (8, 128) and (np.diff(indices) > 0).all(), "Bad indices")
        cells = indices // 512 * 8 + indices % 64 // 8
        counts = [len(np.unique(row)) for row in cells]
        require(self.rule == "original" or min(counts) == 64, "Coverage gap")
        return pred, counts


def protocol(rows):
    require(spec(rows) == read(REF / "protocol.json"), "Different R16 source or cohort")
    return dict(reference=digest(REF / "protocol.json"), baseline=digest(REF / "frozen.json"),
                checkpoint=CHECKPOINT, code=digest(Path(__file__)),
                retriever=digest(ROOT / "third_party/effective_omnisam/model/modules/sparse_memory_retriever.py"),
                arms={name: list(config) for name, config in ARMS.items()}, trace=trace("s12"),
                anchors="19 rare first, one extremum per empty 8x8 cell, then global uncertainty",
                offset="Start + shift in original columns, output rolled back to original coordinates",
                primary={"full": ["context-s12", "context-edge", "joint-s12"],
                         "seam": ["center-s12", "center-first"]},
                secondary="Interior, per-class IoU, joint interaction and all remaining contrasts",
                bootstrap="10000 paired draws within each R16 group, seed 1234, pointwise 95%",
                scope="R16 development images, no text, calibration, labels at inference or training")


def worker(tasks, smoke, monitor):
    model = Trial()
    results = []
    samples = []
    for index, (row, arm) in enumerate(tasks):
        path = Path(row["path"])
        require(digest(path) == row["rgb"] and row["checkpoint"] == CHECKPOINT, "Invalid input")
        pred, cells = model.run(path, arm)
        key = row["key"]
        if not smoke:
            with (OUT / arm / (key + ".npy")).open("xb") as stream:
                np.save(stream, pred, allow_pickle=False)
        results.append(dict(key=key, arm=arm, sha=sha256(pred.tobytes()).hexdigest(), cells=cells))
        if monitor and index % 8 == 2:
            info = subprocess.check_output(["nvidia-smi", "-i", "0", "--format=csv,noheader,nounits",
                                            "--query-gpu=utilization.gpu,memory.used"], text=True)
            util, used = map(int, info.strip().split(","))
            samples.append(dict(step=index + 1, gpu_percent=util, device_mib=used))
            print("Shard progress", index + 1, "/", len(tasks), samples[-1], flush=True)
    return results, model.t.cuda.max_memory_allocated() / 2**20, samples


def run(workers, smoke):
    rows = manifest(ROOT / "runs/round10")
    plan = protocol(rows)
    if smoke:
        rows = [next(row for row in rows if row["part"] == part) for part in ("syn", "dense", "replica")]
        arms = list(ARMS)
    else:
        arms = list(ARMS)[1:]
        OUT.mkdir(parents=True, exist_ok=False)
        save(OUT / "protocol.json", plan)
        for arm in arms:
            (OUT / arm).mkdir()
    tasks = [(row, arm) for row in rows for arm in arms]
    records = {}
    samples = []
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(worker, tasks[index::workers], smoke, index == 0) for index in range(workers)]
        for future in as_completed(jobs):
            batch, peak, utilization = future.result()
            samples.extend(utilization)
            for record in batch:
                records[record["key"], record["arm"]] = record
            print(len(records), "/", len(tasks), "worker peak MiB", round(peak), flush=True)
    ordered = [records[row["key"], arm] for row, arm in tasks]
    if smoke:
        original = {row["key"]: row["sha"][PRIOR.index("s12")] for row in read(REF / "frozen.json")["records"]}
        for row in rows:
            key = row["key"]
            require(records[key, "s12"]["sha"] == original[key], "Baseline mismatch " + key)
            require(len({records[key, arm]["sha"] for arm in arms}) == len(arms), "Duplicate arms")
    else:
        save(OUT / "frozen.json", dict(protocol=digest(OUT / "protocol.json"), records=ordered,
             workers=workers, samples=samples, elapsed_s=time.monotonic() - start))
    print("PASS", len(ordered), "predictions, wall seconds", round(time.monotonic() - start, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "infer"])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    require(1 <= args.workers <= 18, "Invalid number of workers")
    run(args.workers, args.stage == "smoke")