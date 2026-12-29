"""Frozen R32 requests, fresh SAM2 contours, no target annotations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
import time

import numpy as np

import round32_review as review
from round16_visual import OUT as VIS, ROOT, digest, manifest, read, require, save
from round28_grid_extract import load_rgb

OUT = ROOT / "results/round34/i1_sam"
DESIGN = "b2e7a9cf02d7901ea92483f2c9ffb43d505ee2aa03a21a70d211319e1b2cae93"
WEIGHTS = ROOT.parent / "weights/sam2.1_hiera_small.pt"
EXPECTED = "6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38"
CONFIG = "configs/sam2.1/sam2.1_hiera_s.yaml"
FEATURES = OUT / "contours.npz"
FROZEN = OUT / "frozen.json"
MODES = ["plurality", "contour", "zoom_consensus", "circular_consensus", "either_consensus"]


def inputs():
    require(digest(OUT / "design.json") == DESIGN and read(OUT / "design.json")["modes"] == MODES,
            "Changed R34 design")
    plan = review.proposals()
    require(plan == read(review.PLAN), "Changed R32 requests")
    lock = read(review.PUBLIC / "frozen.json")
    require(lock["plan"] == digest(review.PLAN) and lock["views"] == digest(review.PUBLIC / "views.npz"),
            "Changed R32 view lock")
    cells = np.asarray(plan["cells"]).T
    unique = [np.unique(row) for row in cells]
    with np.load(review.PUBLIC / "views.npz", allow_pickle=False) as views:
        require(views["ids"].tolist() == plan["ids"] and np.array_equal(views["cells"], np.concatenate(unique)),
                "Mismatched R32 view order")
    return plan, unique


def location(cell):
    band, column = divmod(int(cell), 32)
    top = min(144, max(0, band * 80 + 40 - 128))
    offset = 80 * band - top
    horizontal = (column * 64 - 96 + np.arange(256)) % 2048
    return top, horizontal, offset


def prompts(offset):
    inner = [(col, offset + row) for row in range(8, 80, 16) for col in range(104, 160, 16)]
    sides = [(col, offset + row) for col in (88, 168) for row in range(10, 80, 20)]
    edges = [(col, offset + row) for row in (-8, 88) for col in range(104, 160, 16)]
    points = np.array(inner + sides + edges, np.float32).clip(0, 255)
    require(points.shape == (36, 2) and len(np.unique(points, axis=0)) == 36, "Duplicate prompts")
    return points[:, None, :]


def masks(predictor, image, labels, offset):
    predictor.set_image(image)
    points = prompts(offset)
    logits, quality, _ = predictor.predict(point_coords=points, point_labels=np.ones((len(points), 1), np.int32),
                                           multimask_output=True, return_logits=True)
    require(logits.shape == (36, 3, 256, 256) and quality.shape == (36, 3) and
            np.isfinite(logits).all() and np.isfinite(quality).all(), "Invalid SAM2 outputs")
    logits = logits.reshape(108, 256, 256)
    stable = (logits > 1).sum((1, 2)) / (logits > -1).sum((1, 2)).clip(1)
    selected = logits > 0
    inside = selected[:, offset:offset+80, 96:160].copy()
    selected[:, offset:offset+80, 96:160] = False
    votes = selected.reshape(108, -1).astype(np.float32) @ np.eye(13, dtype=np.float32)[labels.ravel()]
    require(np.array_equal(votes.sum(1), selected.sum((1, 2))), "External vote accounting")
    return dict(quality=quality.ravel(), stability=stable, votes=votes.astype(np.uint16),
                bits=np.packbits(inside, axis=2))


def worker(job):
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    tasks, smoke, monitor = job
    model = build_sam2(CONFIG, str(WEIGHTS), device="cuda", apply_postprocessing=False)
    predictor = SAM2ImagePredictor(model)
    require(not model.training and all(not param.is_floating_point() or param.dtype == torch.float32
                                      for param in model.parameters()), "Expected frozen FP32 SAM2")
    results, samples = [], []
    calls = 0
    with torch.inference_mode():
        for index, (key, path, rgb, expected, cells) in enumerate(tasks):
            image = load_rgb((key, path, rgb))
            pred = np.load(VIS / "d18" / (key + ".npy"), allow_pickle=False)
            require(sha256(pred.tobytes()).hexdigest() == expected, "Wrong semantic mask: " + key)
            for cell in cells:
                top, cols, offset = location(cell)
                crop = np.ascontiguousarray(image[top:top+256, cols])
                labels = pred[top:top+256, cols]
                result = masks(predictor, crop, labels, offset)
                if smoke and not calls:
                    changed = labels.copy()
                    changed[offset:offset+80, 96:160] = (changed[offset:offset+80, 96:160] + 1) % 13
                    repeat = masks(predictor, crop, changed, offset)
                    require(all(np.array_equal(result[name], repeat[name]) for name in result),
                            "Inside labels leaked into verification")
                results.append((key, int(cell), result))
                calls += 1
            if monitor and index % 3 == 1:
                info = subprocess.check_output(["nvidia-smi", "-i", "0", "--format=csv,noheader,nounits",
                                                "--query-gpu=utilization.gpu,memory.used"], text=True)
                util, used = map(int, info.strip().split(","))
                samples.append(dict(calls=calls, gpu_percent=util, device_mib=used))
                print("Shard", samples[-1], flush=True)
    return results, samples, dict(peak_mib=torch.cuda.max_memory_allocated()/2**20,
                                  torch=str(torch.__version__), gpu=torch.cuda.get_device_name())


def run(smoke, workers):
    plan, unique = inputs()
    require(digest(WEIGHTS) == EXPECTED and 1 <= workers <= 14, "Weights or concurrency")
    require(smoke or not (FEATURES.exists() or FROZEN.exists()), "Existing R34 outputs")
    rows = {row["key"]: row for row in manifest(ROOT / "runs/round10")}
    ref = ROOT / "results/round16/visual"
    require(digest(VIS / "frozen.json") == digest(ref / "frozen.json"), "Wrong R16 cache")
    hashes = {row["key"]: row["sha"][0] for row in read(ref / "frozen.json")["records"]}
    tasks = [(key, Path(rows[key]["path"]), rows[key]["rgb"], hashes[key], cells)
             for key, cells in zip(plan["ids"], unique, strict=True)]
    if smoke:
        tasks = [tasks[plan["parts"].index(part)] for part in ("dense", "syn", "replica")]
    workers = min(workers, len(tasks))
    shards, loads = [[] for _ in range(workers)], np.zeros(workers, int)
    for task in sorted(tasks, key=lambda item: -len(item[-1])):
        slot = int(loads.argmin())
        shards[slot].append(task)
        loads[slot] += len(task[-1])
    start = time.monotonic()
    records, samples, devices = {}, [], []
    with ProcessPoolExecutor(workers) as pool:
        jobs = [(shard, smoke, rank == 0) for rank, shard in enumerate(shards)]
        for batch, readings, device in pool.map(worker, jobs):
            records.update({(key, cell): item for key, cell, item in batch})
            samples.extend(readings)
            devices.append(device)
    ordered = [records[task[0], cell] for task in tasks for cell in task[-1]]
    require(len(ordered) == len(records) == loads.sum(), "Missing or duplicated context")
    arrays = {field: np.stack([row[field] for row in ordered]) for field in ordered[0]}
    elapsed = time.monotonic() - start
    if not smoke:
        with FEATURES.open("xb") as stream:
            np.savez_compressed(stream, **arrays, ids=plan["ids"], cells=np.concatenate(unique))
        save(FROZEN, dict(design=DESIGN, source=digest(review.PLAN), reference=digest(ref / "frozen.json"),
             features=digest(FEATURES), code=digest(Path(__file__)), weights=EXPECTED, config=CONFIG,
             contexts=len(records), workers=workers, devices=devices, elapsed_s=elapsed, samples=samples))
    print("PASS contexts", len(records), "masks", arrays["quality"].size, "seconds", round(elapsed, 2),
          "peak per worker MiB", max(row["peak_mib"] for row in devices))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "infer"])
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.stage == "smoke", args.workers)