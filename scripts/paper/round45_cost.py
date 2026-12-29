"""Paired batch-one timings for the demand policy and its R44 anchors."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from round45_demand import (ARMS, LOCK, PUBLIC, SPEC, Outdoor, cost, digest, fingerprint,
                            infer, inputs, oof, read, require, save, verify)
from round9_verify import interval, weights

FOLDER = PUBLIC / "cost"
PROTOCOL = FOLDER / "protocol.json"
REPORT = FOLDER / "metrics.json"
VIEWS = dict(raw=0, full=160, active=40, uniform=40, active_spread=40)
ORDER = list(VIEWS) + list(reversed(VIEWS))


def protocol():
    previous = cost.protocol()
    require(previous == read(cost.SPEC) and digest(SPEC) == read(LOCK)["protocol"], "Changed anchors")
    return dict(r44=digest(cost.SPEC), code=digest(Path(__file__)), lock=digest(LOCK), views=VIEWS,
                queue=previous["queue"], order=ORDER, warm=2, repeats=2,
                scope="R44 decoded RGB to CPU labels including online visual selection and CLIP if enabled; "
                      "one resident policy per process. Synchronized wall time and NVML block energy, no idle subtraction.")


def block(index, smoke):
    import torch
    spec = protocol()
    require(smoke or read(PROTOCOL) == spec, "Timing protocol drift")
    arm = ORDER[index]
    require(not cost.compute_pids() and torch.cuda.device_count() == 1, "Exclusive GPU required")
    tasks = {row["key"]: (row, fit) for row, fit in inputs()[1]}
    records = read(LOCK)["records"]
    decoded = []
    for key in spec["queue"][:2] if smoke else spec["queue"]:
        row, fit = tasks[key]
        path = Path(row["path"])
        require(digest(path) == row["rgb"], "Changed RGB")
        with Image.open(path) as image:
            decoded.append((key, np.array(image.convert("RGB")), fit))
    cuda = torch.cuda
    model = Outdoor("s12")
    results = []
    with torch.no_grad():
        text = cost.OnlineText(torch) if VIEWS[arm] else None
        cuda.synchronize()
        cuda.empty_cache()
        resident = cuda.memory_allocated()
        own = cost.compute_pids()
        require(len(own) == 1, "Shared device")
        meter = cost.Counter()
        for position, (key, rgb, fit) in enumerate(decoded):
            cuda.synchronize()
            if position == 2:
                require(cost.compute_pids() == own, "GPU in use")
                before = meter.read()
                started = time.perf_counter()
            cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            mask = infer(model, text, rgb, key, fit, arm)
            cuda.synchronize()
            ms = 1000 * (time.perf_counter() - start)
            actual = fingerprint(mask)
            require(actual == records[key]["sha"][ARMS.index(arm)], "Timing output drift: " + key + " " + arm)
            results.append(dict(key=key, sha=actual, ms=ms, warm=position < 2, allocated=cuda.max_memory_allocated(),
                                reserved=cuda.max_memory_reserved(), tokens=sum(model.tokens)))
        if smoke:
            meter.close()
            print("PASS batch-one", arm, len(results), "matching warmups")
            return
        elapsed = time.perf_counter() - started
        after = meter.read()
        meter.close()
    require(cost.compute_pids() == own and after > before, "Contended block or no energy reading")
    save(FOLDER / f"block{index}.json", dict(arm=arm, protocol=digest(PROTOCOL), rows=results, resident=resident,
         start_mj=before, stop_mj=after, elapsed_s=elapsed, device=cuda.get_device_name(), torch=str(torch.__version__),
         cuda=torch.version.cuda, clip=text.version if text else None))
    print("PASS block", index, arm, "ms", np.mean([row["ms"] for row in results[2:]]), flush=True)


def summarize():
    spec = protocol()
    require(read(PROTOCOL) == spec, "Changed cost protocol")
    records = read(LOCK)["records"]
    groups = {arm: [] for arm in VIEWS}
    devices, versions = set(), set()
    previous = 0
    for index, arm in enumerate(ORDER):
        entry = read(FOLDER / f"block{index}.json")
        devices.add((entry["device"], entry["torch"], entry["cuda"]))
        if entry["clip"]:
            versions.add(entry["clip"])
        require(entry["arm"] == arm and entry["protocol"] == digest(PROTOCOL) and entry["elapsed_s"] > 0
                and entry["stop_mj"] > entry["start_mj"] >= previous and bool(entry["clip"]) == bool(VIEWS[arm])
                and [record["key"] for record in entry["rows"]] == spec["queue"], "Invalid block")
        previous = entry["stop_mj"]
        for position, row in enumerate(entry["rows"]):
            require(row["warm"] == (position < 2) and row["sha"] == records[row["key"]]["sha"][ARMS.index(arm)]
                    and row["tokens"] == 1536 and row["ms"] > 0 and row["reserved"] >= row["allocated"] > 0,
                    "Invalid paired timing")
        groups[arm].append(entry)
    require(len(devices) == len(versions) == 1, "Environment mismatch")
    stats, means = {}, {}
    for arm, blocks in groups.items():
        times = np.array([[row["ms"] for row in block["rows"][2:]] for block in blocks])
        require(times.shape == (2, 12), "Unpaired repeats")
        means[arm] = weights(12) @ times.mean(0) / 12
        rows = [row for block in blocks for row in block["rows"][2:]]
        energy = [(block["stop_mj"] - block["start_mj"]) / 12000 for block in blocks]
        stats[arm] = dict(mean_ms=interval(means[arm]), p50_ms=float(np.median(times)),
                          p95_ms=float(np.percentile(times, 95)), block_ms=times.mean(1).tolist(),
                          resident_mib=max(block["resident"] for block in blocks) / 2**20,
                          peak_mib=max(row["allocated"] for row in rows) / 2**20,
                          reserved_mib=max(row["reserved"] for row in rows) / 2**20,
                          block_j=energy, joules=sum(energy) / 2, views=VIEWS[arm])
    pairs = {}
    for new, old in (("active", "full"), ("active", "raw"), ("active", "uniform"),
                     ("active_spread", "full"), ("active_spread", "active"), ("full", "raw")):
        pairs[new + "-" + old] = dict(delta_ms=interval(means[new] - means[old]),
            speedup=interval(means[old] / means[new]),
            energy_saved_pct=100 * (1 - stats[new]["joules"] / stats[old]["joules"]),
            peak_saved_pct=100 * (1 - stats[new]["peak_mib"] / stats[old]["peak_mib"]))
    return dict(protocol=digest(PROTOCOL), device=list(next(iter(devices))), clip=next(iter(versions)),
                blocks=[digest(FOLDER / f"block{index}.json") for index in range(len(ORDER))], arms=stats, pairs=pairs)


def run(stage):
    verify(inputs()[0])
    if stage == "measure":
        FOLDER.mkdir(exist_ok=True)
        if not PROTOCOL.exists():
            save(PROTOCOL, protocol())
        require(read(PROTOCOL) == protocol() and not REPORT.exists(), "Existing or changed timing")
        for index in range(len(ORDER)):
            if not (FOLDER / f"block{index}.json").exists():
                subprocess.run([sys.executable, "-B", "-u", __file__, "block", "--index", str(index)], check=True)
    report = summarize()
    if stage == "measure":
        save(REPORT, report)
    require(oof.compare(report, read(REPORT)), "Different cost replay")
    print("PASS", stage, report["pairs"]["active-full"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "measure", "block", "verify"))
    parser.add_argument("--index", type=int, default=2)
    args = parser.parse_args()
    if args.stage in ("block", "smoke"):
        block(args.index, args.stage == "smoke")
    else:
        run(args.stage)