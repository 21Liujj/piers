"""Freeze RGB-only open-CLIP localization before accessing semantic predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image

from round11_active import ROOT, digest, manifest, read, require
from round11_lite import save
from round18_clip_extract import MEAN, STD, NAMES, PROMPTS
from round19_i1_domain import WEIGHTS

PUBLIC = ROOT / "results/round28/i1_grid"
OUT = ROOT / "runs/round28/i1_grid"
DESIGN = "e2b682e9e30b02d245f8c67443eaaf589ca0a8b19ca889bd862f31cbcd41e63d"
TEXT = [template.format(name) for name in NAMES for template in PROMPTS]
CLASSES = len(NAMES)


def plan():
    path = PUBLIC / "design.json"
    require(digest(path) == DESIGN and CLASSES == 11, "R28 design mismatch")
    return read(path)


def load_rgb(row):
    key, path, expected = row
    require(digest(path) == expected, "Changed RGB: " + key)
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    require(rgb.shape == (400, 2048, 3), "Invalid RGB shape")
    return rgb


def windows(images):
    import torch

    axis = torch.arange(128, device=images.device)
    top = (torch.arange(5, device=images.device) * 80 - 24).clamp(0, 272)
    left = torch.arange(32, device=images.device) * 64 - 32
    rows = (top[:, None] + axis)[:, None, :, None]
    cols = ((left[:, None] + axis) % 2048)[None, :, None, :]
    return images[:, rows, cols]


def nominate(sim):
    require(sim.shape[1:] == (5, 32, CLASSES) and sim.dtype == np.float32
            and np.max(np.abs(sim)) <= 1.0001, "Bad cosine tensor")
    values = sim.astype(np.float64)
    values -= values.mean(axis=-1, keepdims=True)
    return values, values.argmax(2).astype(np.uint8)


def worker(job):
    import open_clip
    import torch
    from torch.nn import functional

    shard, weights, batch, monitor, smoke = job
    model = open_clip.create_model("ViT-B-32", pretrained=str(weights), device="cuda").eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    mean, std = (torch.tensor(values, device="cuda").view(1, 3, 1, 1) for values in (MEAN, STD))
    outputs, readings = [], []
    with torch.inference_mode(), ThreadPoolExecutor(3) as pool:
        text = model.encode_text(tokenizer(TEXT).cuda(), normalize=True)
        text = functional.normalize(text.reshape(CLASSES, len(PROMPTS), -1).mean(1), dim=1)
        pending = [pool.submit(load_rgb, row) for row in shard[:batch]]
        for start in range(0, len(shard), batch):
            current = pending
            pending = [pool.submit(load_rgb, row) for row in shard[start + batch:start + 2 * batch]]
            images = torch.from_numpy(np.stack([task.result() for task in current])).cuda()
            crops = windows(images)
            require(crops.shape == (len(images), 5, 32, 128, 128, 3), "Bad grid axes")
            if smoke:
                require(torch.equal(windows(images.roll(1024, 2)), crops.roll(16, 2))
                        and torch.equal(crops[:, 0, 0, :, :32], images[:, :128, -32:])
                        and torch.equal(crops[:, -1, -1, :, -32:], images[:, -128:, :32]), "Seam wrap")
            small = crops.flatten(0, 2).permute(0, 3, 1, 2).float().div_(255)
            views = functional.interpolate((small - mean) / std, size=(224, 224), mode="bicubic",
                                           align_corners=False, antialias=True)
            sim = (model.encode_image(views, normalize=True) @ text.T).cpu().numpy()
            outputs.append(sim.reshape(len(images), 5, 32, CLASSES))
            if monitor and start and start % (batch * 4) == 0:
                info = subprocess.check_output(["nvidia-smi", "-i", "0", "--format=csv,noheader,nounits",
                                                "--query-gpu=utilization.gpu,memory.used"], text=True)
                util, used = map(int, info.strip().split(","))
                readings.append(dict(images=start + len(images), gpu_percent=util, device_mib=used))
                print("Shard", len(shard), readings[-1], flush=True)
    return np.concatenate(outputs), readings, dict(clip=open_clip.__version__, torch=str(torch.__version__),
             gpu=torch.cuda.get_device_name(), peak_mib=torch.cuda.max_memory_allocated() / 2**20)


def run(smoke, workers, batch, weights):
    plan()
    require(smoke or not OUT.exists(), "Existing R28 grid")
    require(digest(weights) == WEIGHTS and 1 <= workers <= 4 and 1 <= batch <= 4, "Weights or batch")
    rows = [(row["key"], Path(row["path"]), row["rgb"]) for row in manifest(ROOT / "runs/round10")]
    if smoke:
        rows = [rows[index] for index in (0, 80, 180)]
    workers = min(workers, len(rows))
    tasks = [(rows[rank::workers], weights, batch, rank == 0, smoke) for rank in range(workers)]
    start = time.monotonic()
    scores = np.empty((len(rows), 5, 32, CLASSES), np.float32)
    samples, devices = [], []
    with ProcessPoolExecutor(workers) as pool:
        for rank, (values, readings, device) in enumerate(pool.map(worker, tasks)):
            require(values.shape == scores[rank::workers].shape, "Missing grid rows")
            scores[rank::workers] = values
            samples.extend(readings)
            devices.append(device)
    values, picks = nominate(scores)
    repeated = []
    for index, band in np.argwhere((np.ptp(scores, axis=2) == 0).any(-1)):
        top = min(272, max(0, int(band) * 80 - 24))
        strip = load_rgb(rows[index])[top:top + 128]
        require(np.array_equal(strip[:, :-64], strip[:, 64:]) and
                np.all(np.ptp(scores[index, band], axis=0) < 1e-5), "Unexpected constant response")
        repeated.append([rows[index][0], int(band)])
    ties = int(((values == values.max(2, keepdims=True)).sum(2) > 1).sum())
    print("Repeated RGB bands", repeated, "tied maxima", ties, flush=True)
    elapsed = time.monotonic() - start
    if not smoke:
        OUT.mkdir(parents=True, exist_ok=False)
        path = OUT / "grid.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream, ids=[row[0] for row in rows], rgb=[row[2] for row in rows],
                                sim=scores, picks=picks, prompts=TEXT)
        save(OUT / "frozen.json", dict(design=DESIGN, grid=digest(path), weights=WEIGHTS,
             code=digest(Path(__file__)), samples=samples, devices=devices, elapsed_s=elapsed,
             workers=workers, batch=batch, repeated=repeated, tied_maxima=ties))
    print("PASS RGB grid", scores.shape, "nominations", picks.size, "elapsed", round(elapsed, 2), devices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "extract"])
    parser.add_argument("--weights", type=Path, default=ROOT.parent / "clip_cache/open_clip_pytorch_model.bin")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch", type=int, default=3)
    args = parser.parse_args()
    run(args.stage == "smoke", args.workers, args.batch, args.weights)