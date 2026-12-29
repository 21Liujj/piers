"""R26: label-free full/erased CLIP evidence for all thirteen d18 channels."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image

from round11_active import ROOT, digest, read, require
from round11_lite import save
from round18_clip_extract import MEAN, STD, NAMES, PROMPTS, VIS, source
from round19_i1_domain import WEIGHTS, VISUAL
from round20_wild_predict import RGB, OUT as WILD, CHECKPOINT

OUT = ROOT / "runs/round26/i1_queries"
PUBLIC = ROOT / "results/round26/i1_queries"
DESIGN = "ad98cc50201a2a4cb944db0a60b8e5bea8a0cc95679c4f1602a9715400cc81fc"
CLASSES = (*NAMES, "person", "car")
CHANNELS = len(CLASSES)
TEXT = [template.format(name) for name in CLASSES for template in PROMPTS]


def design():
    path = PUBLIC / "design.json"
    plan = read(path)
    require(digest(path) == DESIGN and plan["classes"] == list(CLASSES), "R26 design drift")
    return plan


def sources():
    design()
    for folder, archive in [(VIS, VISUAL), (WILD, ROOT / "results/round20/d18")]:
        lock = read(folder / "frozen.json")
        require(digest(folder / "frozen.json") == digest(archive / "frozen.json") and
                lock["protocol"] == digest(folder / "protocol.json") and
                read(folder / "protocol.json")["checkpoint"] == CHECKPOINT, "Unpaired d18 inputs")
    rows = [(key, Path(path), VIS / "d18" / (key + ".npy"), rgb, pred)
            for _, key, path, rgb, pred in source("d18")]
    refs = read(WILD / "frozen.json")["records"]
    for row in read(WILD / "protocol.json")["rows"]:
        key = row["key"]
        rows.append((key, RGB / (str(row["id"]) + ".png"), WILD / (key + ".npy"),
                     row["rgb"], refs[key]))
    require(len(rows) == 666 and len({row[3] for row in rows}) == 666, "Cohort size or RGB repeat")
    return rows


def prepare(row):
    key, path, prediction, rgb, pred_sha = row
    labels = np.load(prediction, allow_pickle=False)
    require(sha256(labels.tobytes()).hexdigest() == pred_sha and digest(path) == rgb,
            "Image or prediction changed: " + key)
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"))
    require(pixels.shape == (400, 2048, 3) and labels.shape == (400, 2048)
            and labels.dtype == np.uint8 and labels.max() < CHANNELS, "Bad d18 mask")
    masks = labels[None] == np.arange(CHANNELS)[:, None, None]
    cols = masks.sum(1)
    prefix = np.pad(np.concatenate((cols, cols[:, :399]), axis=1).cumsum(1), ((0, 0), (1, 0)))
    density = prefix[:, 400:] - prefix[:, :-400]
    start = density.argmax(1)
    support = density.max(1)
    rows = masks.sum(2)
    area = rows.sum(1)
    den = area.clip(1)
    tiles = masks.reshape(CHANNELS, 8, 50, 32, 64).sum((2, 4)).reshape(CHANNELS, -1)
    latitude = (np.arange(400) + .5) / 400
    center = rows @ latitude / den
    spread = np.sqrt((rows @ (latitude ** 2) / den - center ** 2).clip(0))
    geometry = np.column_stack([np.log1p(area), np.log1p((rows > 0).sum(1)), center, spread,
                                tiles.max(1) / den, np.log1p((tiles > 0).sum(1))])
    return pixels, labels, dict(ids=key, rgb=rgb, pred_sha=pred_sha, start=start, n=support,
                                area=area, geom=geometry)


def encode(job):
    import open_clip
    import torch
    from torch.nn import functional as functional

    indices, rows, weights, batch, threads, monitor = job
    model = open_clip.create_model("ViT-B-32", pretrained=str(weights), device="cuda").eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    mean, std = (torch.tensor(value, device="cuda").view(1, 3, 1, 1) for value in (MEAN, STD))
    records, samples = [], []
    with torch.inference_mode(), ThreadPoolExecutor(threads) as pool:
        text = model.encode_text(tokenizer(TEXT).cuda(), normalize=True)
        text = functional.normalize(text.reshape(CHANNELS, len(PROMPTS), -1).mean(1), dim=1)
        channels = torch.arange(CHANNELS, device="cuda")[None, :, None, None]
        columns = torch.arange(400, device="cuda")
        pending = [pool.submit(prepare, row) for row in rows[:batch]]
        for offset in range(0, len(rows), batch):
            chunk = pending
            pending = [pool.submit(prepare, row) for row in rows[offset + batch:offset + 2 * batch]]
            pixels, labels, meta = zip(*(future.result() for future in chunk))
            images = torch.from_numpy(np.stack(pixels)).cuda().transpose(1, 2)
            hard = torch.from_numpy(np.stack(labels)).cuda().transpose(1, 2)
            origins = torch.from_numpy(np.stack([record["start"] for record in meta])).cuda()
            index = (origins[:, :, None] + columns) % 2048
            owner = torch.arange(len(chunk), device="cuda")[:, None, None]
            crop = images[owner, index].permute(0, 1, 4, 3, 2).flatten(0, 1)
            mask = hard[owner, index].transpose(2, 3) == channels
            require(np.array_equal(mask.sum((2, 3)).cpu().numpy(), np.stack([row["n"] for row in meta])),
                    "Wrong cyclic crop")
            normalized = (crop.float().div_(255) - mean) / std
            pair = torch.stack((normalized, normalized * ~mask.flatten(0, 1)[:, None]), 1).flatten(0, 1)
            views = functional.interpolate(pair, size=(224, 224), mode="bicubic",
                                           align_corners=False, antialias=True)
            encoded = model.encode_image(views, normalize=True)
            sim = (encoded @ text.T).reshape(len(meta), CHANNELS, 2, CHANNELS).cpu().numpy()
            require(sim.dtype == np.float32 and np.isfinite(sim).all(), "Invalid similarities")
            records.extend(dict(**record, sim=values) for record, values in zip(meta, sim))
            if monitor and offset > 0:
                info = subprocess.check_output(["nvidia-smi", "-i", "0", "--format=csv,noheader,nounits",
                                                "--query-gpu=utilization.gpu,memory.used"], text=True)
                util, used = map(int, info.strip().split(","))
                samples.append(dict(step=len(records), gpu_percent=util, device_mib=used))
                print("Shard", len(records), "/", len(rows), samples[-1], flush=True)
    return list(zip(indices, records)), samples, dict(clip=open_clip.__version__, torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(), allocated_mib=torch.cuda.max_memory_allocated() / 2**20)


def check_old(arrays, indices):
    for start, path in [(0, ROOT / "results/round19/i1_domain/paired.npz"),
                        (266, ROOT / "results/round20/i1_wild/paired.npz")]:
        selected = np.flatnonzero((indices >= start) & (indices < (266 if start == 0 else 666)))
        old_rows = indices[selected] - start
        with np.load(path, allow_pickle=False) as old:
            for field in ("ids", "rgb", "pred_sha", "start", "n", "area", "geom"):
                value = arrays[field][selected]
                prior = old[field][old_rows]
                if field == "geom":
                    np.testing.assert_allclose(value[:, :11], prior[:, :, :6], atol=1e-12, rtol=0)
                else:
                    np.testing.assert_array_equal(value[:, :11] if value.ndim == 2 else value, prior)
            diff = np.abs(arrays["sim"][selected, :11, :, :11] - old["sim"][old_rows, :, :2])
            require(diff.max() < 1e-4, "Original CLIP scores changed")
            print(path.parent.name, "original 11-channel max error", float(diff.max()), flush=True)


def run(smoke, weights, workers, batch):
    rows = sources()
    require(digest(weights) == WEIGHTS and 1 <= workers <= 4 and 1 <= batch <= 24, "Weights or batch")
    indices = [0, 80, 180, 266] if smoke else list(range(len(rows)))
    require(smoke or not OUT.exists(), "R26 extraction already exists")
    start = time.monotonic()
    results, samples, devices = {}, [], []
    tasks = []
    for rank in range(workers):
        shard = indices[rank::workers]
        tasks.append((shard, [rows[index] for index in shard], weights, batch, 12 // workers, rank == 0))
    with ProcessPoolExecutor(workers) as pool:
        for records, readings, device in pool.map(encode, tasks):
            results.update(records)
            samples.extend(readings)
            devices.append(device)
    require(sorted(results) == indices, "Incomplete extraction")
    arrays = {name: np.stack([results[index][name] for index in indices]) for name in results[0]}
    check_old(arrays, np.asarray(indices))
    print("PASS", arrays["sim"].shape, devices, flush=True)
    if not smoke:
        OUT.mkdir(exist_ok=False, parents=True)
        path = OUT / "views.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arrays, prompts=TEXT)
        save(OUT / "frozen.json", dict(design=DESIGN, weights=WEIGHTS, checkpoint=CHECKPOINT,
             code=digest(Path(__file__)), views=digest(path), workers=workers, batch=batch,
             elapsed_s=time.monotonic() - start, samples=samples, devices=devices))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "extract"])
    parser.add_argument("--weights", type=Path, default=ROOT.parent / "clip_cache/open_clip_pytorch_model.bin")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    run(args.stage == "smoke", args.weights, args.workers, args.batch)