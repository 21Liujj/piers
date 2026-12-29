"""Exclusive batch-one timings for R46 propagation and three reference paths."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

import round45_cost as prior
from round46_propagate import (LOCK, PUBLIC, Outdoor, cost, demand, digest, fingerprint, infer,
                               inputs, read, require, save, verify)

FOLDER = PUBLIC / "cost"
SPEC = FOLDER / "protocol.json"
REPORT = FOLDER / "metrics.json"
VIEWS = dict(active=40, active_spread=40, robust=40, full=160)
ORDER = list(VIEWS) + list(reversed(VIEWS))


def protocol():
    previous = prior.protocol()
    require(previous == read(prior.PROTOCOL), "R45 timing source drift")
    return dict(code=digest(Path(__file__)), lock=digest(LOCK), parent=digest(prior.PROTOCOL),
                queue=previous["queue"], scope=previous["scope"], views=VIEWS, order=ORDER, warm=2, repeats=2)


def block(index, smoke):
    import torch
    spec, tasks = inputs()
    records = verify(spec)
    bench = protocol()
    require(smoke or bench == read(SPEC), "Changed benchmark")
    require(not cost.compute_pids() and torch.cuda.device_count() == 1, "Exclusive GPU required")
    arm = ORDER[index]
    lookup = {row["key"]: (row, fit) for row, fit, _ in tasks}
    decoded = []
    for key in bench["queue"][:2] if smoke else bench["queue"]:
        row, fit = lookup[key]
        path = Path(row["path"])
        require(digest(path) == row["rgb"], "RGB drift")
        with Image.open(path) as image:
            decoded.append((key, np.array(image.convert("RGB")), fit))
    cuda = torch.cuda
    model = Outdoor("s12")
    readings = []
    with torch.no_grad():
        text = cost.OnlineText(torch)
        cuda.synchronize()
        cuda.empty_cache()
        resident = cuda.memory_allocated()
        own = cost.compute_pids()
        require(len(own) == 1, "Shared device")
        meter = cost.Counter()
        for position, (key, rgb, fit) in enumerate(decoded):
            cuda.synchronize()
            if position == 2:
                require(cost.compute_pids() == own, "Contended device")
                before = meter.read()
            cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            if arm == "robust":
                mask = infer(model, text, rgb, key, fit)
            else:
                mask = demand.infer(model, text, rgb, key, fit, arm)
            cuda.synchronize()
            ms = 1000 * (time.perf_counter() - start)
            actual = fingerprint(mask)
            require(actual == records[key]["sha"][arm], "Online prediction drift: " + key)
            readings.append(dict(key=key, sha=actual, ms=ms, warm=position < 2, allocated=cuda.max_memory_allocated(),
                                 reserved=cuda.max_memory_reserved(), tokens=sum(model.tokens)))
        after = meter.read()
        meter.close()
    if smoke:
        print("PASS online", arm, len(readings), "warmups")
        return
    require(cost.compute_pids() == own and after > before, "Energy or GPU drift")
    save(FOLDER / f"block{index}.json", dict(protocol=digest(SPEC), arm=arm, rows=readings, resident=resident,
         start_mj=before, stop_mj=after, device=cuda.get_device_name(), cuda=torch.version.cuda,
         torch=str(torch.__version__), clip=text.version))
    print("PASS block", index, arm, "ms", np.mean([row["ms"] for row in readings[2:]]), flush=True)


def summarize():
    bench = protocol()
    require(bench == read(SPEC), "Protocol mismatch")
    records = read(LOCK)["records"]
    groups = {arm: [] for arm in VIEWS}
    environment = set()
    last = 0
    for index, arm in enumerate(ORDER):
        entry = read(FOLDER / f"block{index}.json")
        require(entry["arm"] == arm and entry["protocol"] == digest(SPEC) and entry["stop_mj"] > entry["start_mj"] >= last
                and [row["key"] for row in entry["rows"]] == bench["queue"], "Invalid block")
        environment.add(tuple(entry[key] for key in ("device", "torch", "cuda", "clip")))
        last = entry["stop_mj"]
        for position, row in enumerate(entry["rows"]):
            require(row["sha"] == records[row["key"]]["sha"][arm] and row["warm"] == (position < 2)
                    and row["tokens"] == 1536 and row["reserved"] >= row["allocated"] > 0 and row["ms"] > 0,
                    "Unpaired timing")
        groups[arm].append(entry)
    require(len(environment) == 1, "Device or runtime changed")
    stats, means = {}, {}
    for arm, blocks in groups.items():
        times = np.asarray([[row["ms"] for row in block["rows"][2:]] for block in blocks])
        require(times.shape == (2, 12), "Repeat count")
        means[arm] = prior.weights(12) @ times.mean(0) / 12
        energy = [(block["stop_mj"] - block["start_mj"]) / 12000 for block in blocks]
        rows = [row for block in blocks for row in block["rows"][2:]]
        stats[arm] = dict(mean_ms=prior.interval(means[arm]), p50_ms=float(np.median(times)),
                          p95_ms=float(np.percentile(times, 95)), block_ms=times.mean(1).tolist(),
                          block_j=energy, joules=sum(energy) / 2, views=VIEWS[arm],
                          peak_mib=max(row["allocated"] for row in rows) / 2**20,
                          reserved_mib=max(row["reserved"] for row in rows) / 2**20,
                          resident_mib=max(block["resident"] for block in blocks) / 2**20)
    pairs = {arm: dict(delta_ms=prior.interval(means["robust"] - means[arm]),
                       speedup=prior.interval(means[arm] / means["robust"]),
                       energy_saved_pct=100 * (1 - stats["robust"]["joules"] / stats[arm]["joules"]))
             for arm in VIEWS if arm != "robust"}
    return dict(protocol=digest(SPEC), environment=list(next(iter(environment))), arms=stats, robust_minus=pairs,
                blocks=[digest(FOLDER / f"block{index}.json") for index in range(len(ORDER))])


def run(stage):
    verify(inputs()[0])
    if stage == "measure":
        FOLDER.mkdir(exist_ok=True)
        if not SPEC.exists():
            save(SPEC, protocol())
        require(read(SPEC) == protocol() and not REPORT.exists(), "Existing or stale results")
        for index in range(len(ORDER)):
            if not (FOLDER / f"block{index}.json").exists():
                subprocess.run([sys.executable, "-B", "-u", __file__, "block", "--index", str(index)], check=True)
    result = summarize()
    if stage == "measure":
        save(REPORT, result)
    require(demand.oof.compare(read(REPORT), result), "Cost replay drift")
    print("PASS", stage, result["robust_minus"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "measure", "block", "verify"))
    parser.add_argument("--index", type=int, default=2)
    args = parser.parse_args()
    if args.stage in ("smoke", "block"):
        block(args.index, args.stage == "smoke")
    else:
        run(args.stage)