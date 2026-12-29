"""R32: lock one blind-spot review per image and verify unique views on GPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image

import round31_i1_blindspot as prev
from round16_visual import CHECKPOINT, Outdoor, ROOT, digest, manifest, read, require, save
from round28_grid_extract import load_rgb

PUBLIC = ROOT / "results/round32/i1_review"
OUT = ROOT / "runs/round32/i1_review"
DESIGN = "edd6f94570c57d4e55c63436e8279145ad8779b42611656a5c591cca71917ae3"
PLAN = PUBLIC / "proposals.json"
ARMS = prev.ARMS


def proposals():
    require(digest(PUBLIC / "design.json") == DESIGN, "Changed R32 design")
    lock = read(prev.LOCK)
    require(lock["code"] == digest(Path(prev.__file__)) and lock["features"] == digest(prev.FEATURES)
            and lock["grid"] == digest(prev.GRID / "grid.npz") and lock["arms"] == ARMS, "R31 provenance")
    scores, _, data, train, _, meta = prev.load(prev.GRID)
    with np.load(prev.FEATURES, allow_pickle=False) as source:
        require(np.array_equal(source["ids"], data["ids"]) and np.array_equal(source["train"], train), "R31 split")
        area = source["area"][~train]
    eligible = prev.eligible_cells(area)
    scores = scores[~train]
    words = (scores - scores.mean(2, keepdims=True)) / scores.std(2, keepdims=True).clip(.001)
    fractions = area / (80 * 64)
    context = prev.neighborhood(fractions)
    bands = np.broadcast_to(np.eye(5)[None, :, None], (*area.shape[:3], 5))
    picks = np.frombuffer(bytes.fromhex(lock["picks"]), np.uint8).reshape(lock["shape"])
    ranks = np.full(picks.shape, -np.inf)
    for channel, model in enumerate(lock["models"]):
        support = np.log1p(area[..., channel].sum((1, 2)))
        common = np.concatenate([fractions, context, bands,
            np.broadcast_to(support[:, None, None, None], (*area.shape[:3], 1))], axis=3)
        for position, arm in enumerate(ARMS):
            if arm == "neighbor":
                values = context[..., channel]
            elif arm == "rgb":
                values = words[..., channel]
            else:
                params = model["fits"][arm]
                beta = np.asarray(params["beta"])
                feature = common
                if arm != "semantic":
                    shift = prev.SHIFTS.index(arm) + 1 if arm in prev.SHIFTS else 0
                    signal = words[..., (channel + shift) % 11]
                    if arm == "half_turn":
                        signal = np.roll(signal, 16, axis=2)
                    feature = np.concatenate([common, signal[..., None]], axis=3)
                values = beta[0] + ((feature - params["mean"]) / params["scale"]) @ beta[1:]
            allowed = eligible[..., channel]
            ranked = np.where(allowed, values, -np.inf)
            require(np.array_equal(np.where(allowed.any(2), ranked.argmax(2), 255),
                                   picks[position, :, :, channel]), "R31 picks changed")
            ranks[position, :, :, channel] = ranked.max(2)
    require(np.isfinite(ranks.max((2, 3))).all(), "Empty review list")
    band, channel = np.divmod(ranks.reshape(len(ARMS), len(area), -1).argmax(2), 11)
    arm, image = np.indices(band.shape)
    col = picks[arm, image, band, channel].astype(int)
    require(eligible[image, band, col, channel].all(), "Review outside zero support")
    cells = 32 * band + col
    return dict(design=DESIGN, parent=digest(prev.LOCK), code=digest(Path(__file__)),
                checkpoint=CHECKPOINT, ids=data["ids"][~train].tolist(), arms=ARMS,
                parts=np.asarray(meta["part"])[~train].tolist(), cells=cells.tolist(), classes=channel.tolist())


def review(model, image, cell):
    band, col = divmod(int(cell), 32)
    top = min(144, max(0, band * 80 + 40 - 128))
    left = col * 64 + 32 - 128
    patch = image[top:top+256, (left + np.arange(256)) % 2048]
    offset = band * 80 - top
    require(np.array_equal(patch[offset:offset+80, 96:160],
                           image[band*80:band*80+80, col*64:col*64+64]), "Wrong context")
    resized = np.array(Image.fromarray(patch).resize((1024, 1024), Image.Resampling.BICUBIC))
    tensor = model.t.from_numpy(resized).permute(2, 0, 1).contiguous().float().div_(255)
    tensor = ((tensor - model.engine.mean) / model.engine.std).cuda()
    model.bank._init_output_dict_source()
    logits = model.model(0, tensor.unsqueeze(0))[0][0]
    pred = logits[:, offset*4:(offset+80)*4:4, 384:640:4].argmax(0).byte().cpu().numpy()
    model.bank._init_output_dict_source()
    require(pred.shape == (80, 64) and pred.max() < 13 and not model.tokens
            and not model.engine.audit["fallbacks"], "Unexpected verifier")
    return pred


def worker(task):
    rows, monitor, smoke = task
    model = Outdoor("d18")
    model.tokens = []
    outputs, samples = [], []
    with model.t.no_grad():
        for index, (key, path, rgb, cells) in enumerate(rows):
            image = load_rgb((key, path, rgb))
            labels = np.stack([review(model, image, cell) for cell in cells])
            if smoke:
                require(np.array_equal(labels[0], review(model, image, cells[0])), "History leak")
            outputs.append((key, labels))
            if monitor and index % 4 == 1:
                info = subprocess.check_output(["nvidia-smi", "-i", "0", "--format=csv,noheader,nounits",
                                                "--query-gpu=utilization.gpu,memory.used"], text=True)
                util, used = map(int, info.strip().split(","))
                samples.append(dict(images=index+1, gpu_percent=util, device_mib=used))
                print(samples[-1], flush=True)
    return outputs, samples


def run(stage, workers):
    plan = proposals()
    cells = np.asarray(plan["cells"]).T
    locations = [np.unique(row) for row in cells]
    if stage == "prepare":
        save(PLAN, plan)
        print("PASS R31 replay", cells.shape, "requests", cells.size, "unique windows", sum(map(len, locations)))
        return
    require(read(PLAN) == plan and 1 <= workers <= 16, "Changed review inputs")
    smoke = stage == "smoke"
    require(smoke or not (PUBLIC / "views.npz").exists(), "R32 already extracted")
    by_key = {row["key"]: row for row in manifest(ROOT / "runs/round10")}
    rows = [(key, Path(by_key[key]["path"]), by_key[key]["rgb"], chosen)
            for key, chosen in zip(plan["ids"], locations, strict=True)]
    if smoke:
        rows = [rows[plan["parts"].index(part)] for part in ("dense", "syn", "replica")]
    workers = min(workers, len(rows))
    shards = [[] for _ in range(workers)]
    loads = np.zeros(workers, int)
    for row in sorted(rows, key=lambda item: -len(item[3])):
        slot = int(loads.argmin())
        loads[slot] += len(row[3])
        shards[slot].append(row)
    outputs, samples = {}, []
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for records, readings in pool.map(worker, [(shard, rank == 0, smoke) for rank, shard in enumerate(shards)]):
            outputs.update(records)
            samples.extend(readings)
    require(len(outputs) == len(rows), "Missing views")
    elapsed = time.monotonic() - start
    if not smoke:
        path = PUBLIC / "views.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream, ids=plan["ids"], cells=np.concatenate(locations),
                labels=np.concatenate([outputs[key] for key in plan["ids"]]))
        save(PUBLIC / "frozen.json", dict(plan=digest(PLAN), views=digest(path), calls=int(loads.sum()),
             workers=workers, elapsed_s=elapsed, samples=samples))
    print("PASS", stage, len(rows), "images", loads.sum(), "unique views", round(elapsed, 2), "seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "smoke", "infer"])
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    run(args.stage, args.workers)