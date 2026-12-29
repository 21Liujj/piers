"""R27 label-free local contests, paired RGB views and fixed text similarities."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image

from round11_active import ROOT, digest, read, require
from round11_i1_local_extract import candidates, vote, C
from round11_lite import save
from round18_clip_extract import VIS, MEAN, STD, NAMES, PROMPTS, source
from round19_i1_domain import WEIGHTS, VISUAL

PUBLIC = ROOT / "results/round27/i1_local"
OUT = ROOT / "runs/round27/i1_local"
DESIGN = "cda4b6a99791d532a3b687e1859a87106616fac5823fa822f18711e3dc0f5e0f"
TEXT = [template.format(name) for name in NAMES for template in PROMPTS]
TILES = 25 * 128
SIZE = 32


def plan():
    path = PUBLIC / "design.json"
    require(digest(path) == DESIGN and C == len(NAMES) == 11, "Changed R27 design")
    return read(path)


def blocks(pred):
    masks = pred == np.arange(C)[:, None, None]
    _, yy, xx, src, dst, code = candidates(masks, np.zeros_like(masks))
    majority = code % 2 == 1
    group = ((src * C + dst) * TILES + yy // 16 * 128 + xx // 16)[majority]
    order = np.argsort(group, kind="stable")
    pixels = (yy * 2048 + xx)[majority][order]
    groups, start, mass = np.unique(group[order], return_index=True, return_counts=True)
    eligible = np.flatnonzero(mass >= SIZE)
    pairs, counts = np.unique(groups[eligible] // TILES, return_counts=True)
    chosen = []
    for rank in np.lexsort((pairs, -counts))[:4]:
        members = eligible[groups[eligible] // TILES == pairs[rank]]
        priority = np.lexsort((groups[members] % TILES, -mass[members]))
        chosen.extend(members[priority[:min(8, len(members) // 2 * 2)]])
    chosen = np.asarray(chosen, dtype=int)
    offsets = (2 * np.arange(SIZE) + 1) * mass[chosen, None] // (2 * SIZE)
    selected = pixels[start[chosen, None] + offsets]
    pair, tile = np.divmod(groups[chosen], TILES)
    donor, target = np.divmod(pair, C)
    rows, cols = np.divmod(selected, 2048)
    require(np.unique(selected).size == selected.size and np.all(pred[rows, cols] == donor[:, None])
            and np.all(rows // 16 * 128 + cols // 16 == tile[:, None]), "Overlapping or misplaced edit")
    features = [tile // 128, np.log1p(mass[chosen])]
    for radius in (2, 8):
        local = np.stack([vote(mask, radius)[rows, cols] for mask in masks])
        for labels in (donor, target):
            features.append(local[labels, np.arange(len(tile))].mean(1))
    for coord in (rows % 16, cols % 16):
        features.extend([coord.mean(1), coord.std(1)])
    return dict(pair=pair, tile=tile, pixels=selected.astype(np.int32), geom=np.column_stack(features))


def crops(image, actions):
    row, col = np.divmod(actions["tile"], 128)
    delta = np.arange(-24, 40)
    yy = (row[:, None] * 16 + delta).clip(0, 399)
    xx = (col[:, None] * 16 + delta) % 2048
    pictures = image[yy[:, :, None], xx[:, None, :]]
    masks = np.zeros(pictures.shape[:3], bool)
    rows, cols = np.divmod(actions["pixels"], 2048)
    masks[np.arange(len(row))[:, None], 24 + rows % 16, 24 + cols % 16] = True
    require(np.all(masks.sum((1, 2)) == SIZE) and
            np.array_equal(pictures[masks], image[rows, cols].reshape(-1, 3)), "Crop alignment")
    return pictures, masks


def prepare(row):
    _, key, path, rgb, expected = row
    pred = np.load(VIS / "d18" / (key + ".npy"), allow_pickle=False)
    require(digest(Path(path)) == rgb and sha256(pred.tobytes()).hexdigest() == expected
            and pred.shape == (400, 2048) and pred.dtype == np.uint8, "Changed d18 image: " + key)
    actions = blocks(pred)
    with Image.open(path) as stream:
        image = np.asarray(stream.convert("RGB"))
    require(image.shape == (400, 2048, 3), "Wrong RGB dimensions")
    return actions, *crops(image, actions)


def encode(job):
    import cv2
    import open_clip
    import torch
    from torch.nn import functional

    shard, weights, batch, monitor = job
    cv2.setNumThreads(1)
    model = open_clip.create_model("ViT-B-32", pretrained=str(weights), device="cuda").eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    mean, std = (torch.tensor(item, device="cuda").view(1, 3, 1, 1) for item in (MEAN, STD))
    results, samples = [], []
    with torch.inference_mode(), ThreadPoolExecutor(4) as pool:
        text = model.encode_text(tokenizer(TEXT).cuda(), normalize=True)
        text = functional.normalize(text.reshape(C, len(PROMPTS), -1).mean(1), dim=1)
        def enqueue(offset):
            return [pool.submit(prepare, row) for _, row in shard[offset:offset + batch]]
        pending = enqueue(0)
        for offset in range(0, len(shard), batch):
            current, pending = pending, enqueue(offset + batch)
            actions, pictures, masks = zip(*(future.result() for future in current))
            images = torch.from_numpy(np.concatenate(pictures)).cuda().permute(0, 3, 1, 2)
            mask = torch.from_numpy(np.concatenate(masks)).cuda()[:, None]
            normalized = (images.float().div_(255) - mean) / std
            pair = torch.stack((normalized, normalized * ~mask), 1).flatten(0, 1)
            sims = []
            for chunk in pair.split(384):
                if len(chunk):
                    views = functional.interpolate(chunk, size=(224, 224), mode="bicubic",
                                                   align_corners=False, antialias=True)
                    sims.append((model.encode_image(views, normalize=True) @ text.T).cpu().numpy())
            values = np.concatenate(sims).reshape(-1, 2, C) if sims else np.empty((0, 2, C), np.float32)
            cursor = 0
            for index, action in enumerate(actions):
                end = cursor + len(action["tile"])
                results.append((shard[offset + index][0], dict(**action, sim=values[cursor:end])))
                cursor = end
            require(cursor == len(values) and np.isfinite(values).all(), "View counts or scores")
            if monitor and offset:
                info = subprocess.check_output(["nvidia-smi", "-i", "0", "--format=csv,noheader,nounits",
                                                "--query-gpu=utilization.gpu,memory.used"], text=True)
                util, used = map(int, info.strip().split(","))
                samples.append(dict(images=len(results), gpu_percent=util, device_mib=used))
                print("Shard", len(results), "/", len(shard), samples[-1], flush=True)
    return results, samples, dict(clip=open_clip.__version__, torch=str(torch.__version__),
                                  gpu=torch.cuda.get_device_name(), peak_mib=torch.cuda.max_memory_allocated()/2**20)


def run(smoke, workers, batch, weights):
    plan()
    require(smoke or not OUT.exists(), "R27 extraction already exists")
    require(digest(weights) == WEIGHTS and digest(VIS / "frozen.json") == digest(VISUAL / "frozen.json"),
            "Wrong CLIP weights or d18 predictions")
    rows = source("d18")
    require(len(rows) == 266 and 1 <= workers <= 3 and 1 <= batch <= 16, "Invalid job")
    indices = [0, 80, 180] if smoke else list(range(len(rows)))
    tasks = [([(index, rows[index]) for index in indices[rank::workers]], weights, batch, rank == 0)
             for rank in range(workers)]
    start = time.monotonic()
    records, samples, devices = {}, [], []
    with ProcessPoolExecutor(workers) as pool:
        for outputs, readings, device in pool.map(encode, tasks):
            records.update(outputs)
            samples.extend(readings)
            devices.append(device)
    require(sorted(records) == indices, "Incomplete feature extraction")
    counts = [len(records[index]["tile"]) for index in indices]
    values = {key: np.concatenate([records[index][key] for index in indices]) for key in records[0]}
    require(values["sim"].shape == (sum(counts), 2, C) and
            np.any(values["sim"][:, 0] != values["sim"][:, 1]), "No measured removal effect")
    print("PASS", len(indices), "images", sum(counts), "actions", 2 * sum(counts), "views", devices)
    if not smoke:
        OUT.mkdir(exist_ok=False, parents=True)
        path = OUT / "features.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream, **values, ids=[row[1] for row in rows], offsets=np.r_[0, np.cumsum(counts)],
                                rgb=[row[3] for row in rows], pred_sha=[row[4] for row in rows], prompts=TEXT)
        save(OUT / "frozen.json", dict(design=DESIGN, features=digest(path), weights=WEIGHTS,
             reference=digest(VISUAL / "frozen.json"), code=digest(Path(__file__)),
             candidates=digest(Path(__file__).with_name("round11_i1_local_extract.py")),
             workers=workers, batch=batch, devices=devices, samples=samples, elapsed_s=time.monotonic() - start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "extract"])
    parser.add_argument("--weights", type=Path, default=ROOT.parent / "clip_cache/open_clip_pytorch_model.bin")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--batch", type=int, default=10)
    args = parser.parse_args()
    run(args.stage == "smoke", args.workers, args.batch, args.weights)