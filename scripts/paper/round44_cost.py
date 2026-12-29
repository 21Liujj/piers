"""Exclusive, online RGB-to-CPU measurement for the ten R44 system policies."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

import round28_grid_extract as clip
from round13_timing import compute_pids
from round15_energy import Counter
from round16_cost import queue
from round44_predict import (LOCK, MAIN, PLAN, PROTOCOL, PUBLIC, ROOT, Outdoor, corrected,
                             digest, fingerprint, joint, manifest, oof, read, require, save, visual)
from round9_verify import interval, weights

COST = PUBLIC / "cost"
ONLINE = PUBLIC / "online.json"
SPEC = COST / "protocol.json"
REPORT = COST / "metrics.json"
ORDER = MAIN + MAIN[::-1]
WEIGHTS = ROOT.parent / "clip_cache/open_clip_pytorch_model.bin"


def protocol():
    keys = read(ROOT / "results/round16/cost/protocol.json")["queue"]
    require(len(keys) == len(set(keys)) == 14 and read(LOCK)["protocol"] == digest(PROTOCOL)
            and digest(joint.DESIGN) == joint.EXPECTED, "Unpaired reference")
    require(read(ONLINE)["lock"] == digest(LOCK), "Online reference drift")
    return dict(lock=digest(LOCK), online=digest(ONLINE), queue=keys, order=ORDER, warm=2, code=digest(Path(__file__)),
                text_code=digest(Path(clip.__file__)), clip=clip.WEIGHTS, model=visual.CHECKPOINT,
                meter=digest(Path(__file__).with_name("round15_energy.py")),
                unit="One decoded RGB to CPU uint8. Resident model(s), synchronized wall ms. "
                     "Online 160 CLIP views when enabled; prototypes prepared once. NVML device mJ per "
                     "12-image block including instrumentation, no idle subtraction. No prediction cache.")


class OnlineText:
    def __init__(self, torch):
        import open_clip
        require(digest(WEIGHTS) == clip.WEIGHTS, "Changed CLIP checkpoint")
        self.net = open_clip.create_model("ViT-B-32", pretrained=str(WEIGHTS), device="cuda").eval()
        self.version = open_clip.__version__
        tokens = open_clip.get_tokenizer("ViT-B-32")(clip.TEXT).cuda()
        prototypes = self.net.encode_text(tokens, normalize=True).reshape(11, 3, -1).mean(1)
        self.words = torch.nn.functional.normalize(prototypes, dim=1)
        self.mean, self.std = [torch.tensor(value, device="cuda").view(1, 3, 1, 1) for value in (clip.MEAN, clip.STD)]

    def similarities(self, torch, rgb):
        crops = clip.windows(torch.from_numpy(rgb).cuda().unsqueeze(0))
        small = crops.flatten(0, 2).permute(0, 3, 1, 2).float().div_(255)
        views = torch.nn.functional.interpolate((small - self.mean) / self.std, size=(224, 224),
                                                mode="bicubic", align_corners=False, antialias=True)
        scores = (self.net.encode_image(views, normalize=True) @ self.words.T).cpu().numpy()
        return scores.reshape(1, 5, 32, 11)

    def encode(self, torch, rgb):
        grid, _ = clip.nominate(self.similarities(torch, rgb))
        grid = (grid - grid.mean(2, keepdims=True)) / grid.std(2, keepdims=True).clip(.001)
        padded = np.pad(grid[0], ((0, 0), (1, 1), (0, 0)), mode="wrap")
        batch = torch.from_numpy(padded).cuda().permute(2, 0, 1).unsqueeze(0)
        up = torch.nn.functional.interpolate(batch, size=(400, 2176), mode="bilinear", align_corners=False)
        return up[0, :, :, 64:-64].permute(1, 2, 0).contiguous()


def visual_scores(model, rgb, arm):
    torch = model.t
    legacy = arm.startswith("D")
    pixels = (np.array(Image.fromarray(rgb).resize((4096, 1024), Image.Resampling.BICUBIC))
              if legacy else joint.periodic(rgb))
    tensor = torch.from_numpy(pixels).permute(2, 0, 1).contiguous().float().div_(255)
    tensor = ((tensor - model.engine.mean) / model.engine.std).cuda()
    model.tokens, model.pending, model.indices, model.rotations = [], [], None, 0
    for field in ("calls", "fallbacks", "max_tokens"):
        model.engine.audit[field] = 0
    if model.index:
        model.obj.vol = []

    def window(frame, patch):
        logits = model.model(frame, patch.unsqueeze(0).contiguous())[0]
        return logits[0].float().index_select(1, model.rows)[:, :, ::2].softmax(0)

    if legacy:
        starts = list(range(0, 3073, 384))
        patches = torch.empty((9, 13, 400, 512), device="cuda", dtype=torch.float32)
        for direction, order in enumerate((starts, starts[::-1])):
            model.bank._init_output_dict_source()
            for frame, start in enumerate(order):
                prob = window(frame, tensor[:, :, start:start + 1024])
                if direction:
                    patches[8 - frame].add_(prob).mul_(.5)
                else:
                    patches[frame].copy_(prob)
        scores = torch.zeros((13, 400, 2048), device="cuda", dtype=torch.float32)
        for index, start in enumerate(starts):
            scores[:, :, start // 2:start // 2 + 512].add_(patches[index])
    else:
        geometry = PLAN["geometry"]
        layout = geometry["circular" if arm[2] == "1" else "linear"]
        buffers = torch.zeros((2, 13, 400, 2048), device="cuda", dtype=torch.float32)
        for position, group in enumerate(geometry["group_order"]):
            model.bank._init_output_dict_source()
            if model.index:
                model.obj.cache = {}
            canvas = buffers[position // 2]
            for frame, start in enumerate(layout[group]):
                prob = window(frame, tensor.index_select(2, (model.col + 2 * start) % 4096)).mul_(model.taper)
                width = min(512, 2048 - start)
                canvas[:, :, start:start + width].add_(prob[:, :, :width])
                if width < 512:
                    canvas[:, :, :512 - width].add_(prob[:, :, width:])
        scores = buffers[0].add_(buffers[1])
        scores.div_(scores.sum(0))
    model.bank._init_output_dict_source()
    if model.index:
        model.obj.cache = {}
    require(model.tokens == visual.trace(model.arm) and not model.engine.audit["fallbacks"] and not model.pending
            and model.rotations == (32 if model.index else 0), "Unexpected history")
    return scores


def quantize(scores):
    largest, winner = scores.max(0, keepdim=True)
    relative = scores.div_(largest).clamp_min_(1e-10).log_().clamp_min_(-16)
    encoded = relative.mul_(2048).round_().clamp_max_(-1).short().scatter_(0, winner, 0)
    return encoded.permute(1, 2, 0).contiguous().double().div_(2048)


def infer(model, text, arm, rgb, fit):
    scores = visual_scores(model, rgb, arm)
    if text is None:
        return scores.argmax(0).byte().cpu().numpy()
    return corrected(quantize(scores), text.encode(model.t, rgb), fit)[1]


def block(index, smoke=False):
    import torch
    spec = protocol()
    arm = ORDER[index]
    require(smoke or read(SPEC) == spec, "Cost protocol drift")
    require(not compute_pids() and torch.cuda.device_count() == 1, "Exclusive GPU required")
    rows = queue(manifest(ROOT / "results/round10"))
    require([row["key"] for row in rows] == spec["queue"], "Queue drift")
    frozen = read(ONLINE)["records"]
    heads = read(oof.MODEL)["heads"]
    table = read(PROTOCOL)
    require(digest(oof.MODEL) == table["heads"] and table["clip"] == clip.WEIGHTS, "Model drift")
    fits = {entry["key"]: heads[entry["head"]] for entry in table["inputs"]}
    decoded = []
    for row in rows[:2] if smoke else rows:
        path = Path(row["path"])
        require(digest(path) == row["rgb"], "Changed RGB")
        with Image.open(path) as image:
            decoded.append((row["key"], np.array(image.convert("RGB"))))
    cuda = torch.cuda
    model = Outdoor("d18" if arm.startswith("D") else ("s12" if arm[1] == "1" else "d12"))
    results = []
    with torch.no_grad():
        text = OnlineText(torch) if arm[0] == "1" or arm == "D18T" else None
        cuda.synchronize()
        cuda.empty_cache()
        resident = cuda.memory_allocated()
        own = compute_pids()
        require(len(own) == 1, "Unexpected GPU process")
        meter = Counter()
        for position, (key, rgb) in enumerate(decoded):
            cuda.synchronize()
            if position == 2:
                require(compute_pids() == own, "GPU occupied")
                before = meter.read()
                started = time.perf_counter()
            cuda.reset_peak_memory_stats()
            tick = time.perf_counter()
            mask = infer(model, text, arm, rgb, fits[key])
            cuda.synchronize()
            ms = 1000 * (time.perf_counter() - tick)
            actual = fingerprint(mask)
            require(actual == frozen[key][arm], "Online prediction differs: " + arm + " " + key)
            results.append(dict(key=key, warm=position < 2, ms=ms, allocated=cuda.max_memory_allocated(),
                                reserved=cuda.max_memory_reserved(), sha=actual, tokens=sum(model.tokens)))
        if smoke:
            meter.close()
            print("PASS online RGB", arm, len(results), "warm-up masks")
            return
        elapsed = time.perf_counter() - started
        after = meter.read()
        meter.close()
    require(compute_pids() == own and after > before, "GPU occupancy or energy drift")
    save(COST / f"block{index}.json", dict(arm=arm, protocol=digest(SPEC), device=cuda.get_device_name(),
         torch=str(torch.__version__), cuda=torch.version.cuda, clip=text.version if text else None,
         rows=results, resident=resident, calls=18 if arm.startswith("D") else 12, views=160 if text else 0,
         start_mj=before, stop_mj=after, elapsed_s=elapsed))
    print("PASS block", index, arm, "ms", round(np.mean([row["ms"] for row in results[2:]]), 2), flush=True)


def summarize():
    spec = protocol()
    require(spec == read(SPEC), "Different timing protocol")
    frozen = read(ONLINE)["records"]
    groups = {arm: [] for arm in MAIN}
    devices, versions = set(), set()
    previous = 0
    for index, arm in enumerate(ORDER):
        entry = read(COST / f"block{index}.json")
        devices.add((entry["device"], entry["torch"], entry["cuda"]))
        if entry["clip"]:
            versions.add(entry["clip"])
        require(entry["arm"] == arm and entry["protocol"] == digest(SPEC)
                and entry["stop_mj"] > entry["start_mj"] >= previous and entry["elapsed_s"] > 0
                and [record["key"] for record in entry["rows"]] == spec["queue"], "Invalid block")
        previous = entry["stop_mj"]
        mode = "d18" if arm.startswith("D") else ("s12" if arm[1] == "1" else "d12")
        require(entry["views"] == (160 if arm[0] == "1" or arm == "D18T" else 0)
                and entry["calls"] == int(mode[1:]), "Invocation counts")
        for position, record in enumerate(entry["rows"]):
            require(record["warm"] == (position < 2) and record["sha"] == frozen[record["key"]][arm]
                    and record["tokens"] == sum(visual.trace(mode)) and record["ms"] > 0
                    and record["reserved"] >= record["allocated"] > 0, "Invalid timing row")
        groups[arm].append(entry)
    require(len(devices) == len(versions) == 1, "Environment mismatch")
    stats, distributions = {}, {}
    for arm, blocks in groups.items():
        samples = np.array([[row["ms"] for row in entry["rows"][2:]] for entry in blocks])
        require(samples.shape == (2, 12), "Incomplete repeats")
        distributions[arm] = weights(12) @ samples.mean(0) / 12
        records = [row for entry in blocks for row in entry["rows"][2:]]
        energy = [(entry["stop_mj"] - entry["start_mj"]) / 12000 for entry in blocks]
        stats[arm] = dict(mean_ms=interval(distributions[arm]), p50_ms=float(np.median(samples)),
                          p95_ms=float(np.percentile(samples, 95)), block_ms=samples.mean(1).tolist(),
                          peak_mib=max(row["allocated"] for row in records) / 2**20,
                          reserved_mib=max(row["reserved"] for row in records) / 2**20,
                          resident_mib=max(entry["resident"] for entry in blocks) / 2**20,
                          block_j=energy, joules=sum(energy) / 2, reads=records[0]["tokens"],
                          calls=blocks[0]["calls"], views=blocks[0]["views"])
    changes = {}
    for ref in MAIN:
        if ref == "111":
            continue
        changes[ref] = dict(speedup=interval(distributions[ref] / distributions["111"]),
                            delta_ms=interval(distributions["111"] - distributions[ref]),
                            energy_saved_pct=100 * (1 - stats["111"]["joules"] / stats[ref]["joules"]),
                            allocated_saved_pct=100 * (1 - stats["111"]["peak_mib"] / stats[ref]["peak_mib"]))
    return dict(device=list(next(iter(devices))), clip=next(iter(versions)), spec=digest(SPEC),
                blocks=[digest(COST / f"block{index}.json") for index in range(len(ORDER))],
                arms=stats, full_vs=changes)


def run(stage):
    if stage == "measure":
        COST.mkdir(exist_ok=True)
        if not SPEC.exists():
            save(SPEC, protocol())
        require(read(SPEC) == protocol() and not REPORT.exists(), "Existing or stale results")
        for index in range(len(ORDER)):
            if not (COST / f"block{index}.json").exists():
                subprocess.run([sys.executable, "-B", "-u", __file__, "block", "--index", str(index)], check=True)
    result = summarize()
    if stage == "measure":
        save(REPORT, result)
    require(oof.compare(read(REPORT), result), "Cost replay changed")
    print("PASS", stage, "111", result["arms"]["111"], "vs D18", result["full_vs"]["D18"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "block", "measure", "verify"])
    parser.add_argument("--index", type=int, default=7)
    args = parser.parse_args()
    if args.stage in ("block", "smoke"):
        block(args.index, args.stage == "smoke")
    else:
        run(args.stage)