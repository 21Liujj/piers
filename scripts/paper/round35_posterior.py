"""Reproduce R16 d18 and cache winner-preserving relative log probabilities."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from PIL import Image

from round16_visual import (ROOT, CHECKPOINT, Outdoor, digest, manifest, read, require,
                            save, spec, trace)

OUT = ROOT / "runs/round35/i1_dense"
PUBLIC = ROOT / "results/round35/i1_dense"
REFERENCE = ROOT / "results/round16/visual"
LOCK = PUBLIC / "posterior.json"
DESIGN = "c6e5d501796e41072d24533b1b9c90554e7028042ed8c236e013fe118109e26e"
ARMS = ["raw", "bias", "semantic", "joint", "half_turn", *["shift_" + str(num) for num in range(1, 11)]]


def reference(folder):
    rows = manifest(folder / "round10")
    lock = read(REFERENCE / "frozen.json")
    require(digest(PUBLIC / "design.json") == DESIGN and read(PUBLIC / "design.json")["arms"] == ARMS
            and lock["protocol"] == digest(REFERENCE / "protocol.json")
            and spec(rows) == read(REFERENCE / "protocol.json")
            and [row["key"] for row in rows] == [item["key"] for item in lock["records"]], "Changed d18 inputs")
    return [(row, item["sha"][0]) for row, item in zip(rows, lock["records"], strict=True)]


def posterior(model, path, expected):
    torch = model.t
    with Image.open(path) as image:
        rgb = np.array(image.convert("RGB").resize((4096, 1024), Image.Resampling.BICUBIC))
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float().div_(255)
    tensor = ((tensor - model.engine.mean) / model.engine.std).cuda()
    starts = list(range(0, 3073, 384))
    patches = torch.empty((9, 13, 400, 512), device="cuda", dtype=torch.float32)
    model.tokens = []
    for direction, order in enumerate((starts, starts[::-1])):
        model.bank._init_output_dict_source()
        for frame, start in enumerate(order):
            patch = tensor[:, :, start:start+1024].unsqueeze(0).contiguous()
            logits = model.model(frame, patch)[0]
            prob = logits[0].float().index_select(1, model.rows)[:, :, ::2].softmax(0)
            if direction:
                patches[8-frame].add_(prob).mul_(.5)
            else:
                patches[frame].copy_(prob)
            del logits, prob
    model.bank._init_output_dict_source()
    require(model.tokens == trace("d18") and not model.engine.audit["fallbacks"], "Incorrect history")
    sums = torch.zeros((13, 400, 2048), device="cuda", dtype=torch.float32)
    for frame, start in enumerate(starts):
        sums[:, :, start//2:start//2+512].add_(patches[frame])
    largest, hard = sums.max(0, keepdim=True)
    require(bool(torch.isfinite(sums).all() & (largest.min() > 0))
            and sha256(hard.byte().cpu().numpy().tobytes()).hexdigest() == expected, "R16 hard prediction drift")
    relative = sums.div_(largest).clamp_min_(1e-10).log_().clamp_min_(-16)
    encoded = relative.mul_(2048).round_().clamp_max_(-1).short()
    encoded.scatter_(0, hard, 0)
    require(bool(((encoded == 0).sum(0) == 1).all()) and torch.equal(encoded.argmax(0, keepdim=True), hard),
            "Quantized winner changed")
    return encoded.permute(1, 2, 0).contiguous().cpu().numpy()


def worker(job):
    shard, smoke, monitor = job
    model = Outdoor("d18")
    records, samples = {}, []
    with model.t.no_grad():
        for index, (row, expected) in enumerate(shard):
            path = Path(row["path"])
            require(digest(path) == row["rgb"] and row["checkpoint"] == CHECKPOINT, "RGB mismatch")
            values = posterior(model, path, expected)
            key = row["key"]
            if smoke:
                old, hard, _ = model.engine.predict(path, project_on_device=True)
                require(np.array_equal(values.argmax(2), hard), "Native replay error")
                recovered = np.exp(values.astype(np.float32) / 2048)
                recovered /= recovered.sum(2, keepdims=True)
                error = float(np.abs(recovered - old.transpose(1, 2, 0)).max())
                require(error < .001, "Relative logits disagree with public posterior")
                print(key, "max probability error", error, flush=True)
            else:
                with (OUT / (key + ".npy")).open("xb") as stream:
                    np.save(stream, values, allow_pickle=False)
            records[key] = sha256(values.tobytes()).hexdigest()
            if monitor and (index == 0 or index % 2 == 1):
                info = subprocess.check_output(["nvidia-smi", "-i", "0", "--format=csv,noheader,nounits",
                                                "--query-gpu=utilization.gpu,memory.used"], text=True)
                util, used = map(int, info.strip().split(","))
                samples.append(dict(images=index + 1, gpu_percent=util, device_mib=used))
                print("Shard", len(shard), samples[-1], flush=True)
    return records, samples, model.t.cuda.max_memory_allocated() / 2**20


def run(smoke, workers):
    tasks = reference(ROOT / "runs")
    require(1 <= workers <= 16, "Worker count")
    if smoke:
        tasks = [tasks[index] for index in (0, 80, 180)]
    else:
        require(not LOCK.exists() and shutil.disk_usage(ROOT).free > 10 * 2**30, "Archive exists or low space")
        OUT.mkdir(parents=True, exist_ok=False)
    workers = min(workers, len(tasks))
    records, samples, peak = {}, [], 0
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        jobs = [(tasks[rank::workers], smoke, rank == 0) for rank in range(workers)]
        for hashes, readings, allocated in pool.map(worker, jobs):
            records.update(hashes)
            samples.extend(readings)
            peak = max(peak, allocated)
    require(set(records) == {row["key"] for row, _ in tasks}, "Missing posterior")
    elapsed = time.monotonic() - start
    if not smoke:
        save(LOCK, dict(design=DESIGN, reference=digest(REFERENCE / "frozen.json"), checkpoint=CHECKPOINT,
             code=digest(Path(__file__)), records=records, calls=18 * len(tasks), workers=workers,
             elapsed_s=elapsed, samples=samples, peak_worker_mib=peak))
    print("PASS d18 exact winners", len(records), "images, seconds", round(elapsed, 2), "peak MiB", peak)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "infer"])
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()
    run(args.stage == "smoke", args.workers)