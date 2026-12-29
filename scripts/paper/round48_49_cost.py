"""Exclusive CVRG-Pano timings. Offline replay only needs the public ledgers and NumPy."""
import argparse
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import subprocess
import sys
import time

from round11_active import ROOT, digest, read, require
from round9_verify import interval, weights
import numpy as np

PUBLIC = ROOT / "results/round48_49/cvrg"
PLAN = PUBLIC / "protocol.json"
LOCK = PUBLIC / "predictions.json"
AUDIT = ROOT / "results/round47/cvrg_intake/audit.json"
HEADS = ROOT / "results/round37/i1_oof/heads.json"
FOLDER = PUBLIC / "cost"
SPEC = FOLDER / "protocol.json"
REPORT = FOLDER / "metrics.json"
RGB = ROOT.parent / "data_extra/CVRG-Pano/test/rgb"
VIEWS = {"000": 0, "001": 0, "100": 160, "101": 160, "D18": 0, "D18T": 160,
         "010": 0, "011": 0, "110": 160, "111": 160,
         "active": 40, "uniform": 40, "active_spread": 40, "robust": 40}
ORDER = list(VIEWS) + list(reversed(VIEWS))
PAIRS = [("111", arm) for arm in VIEWS if arm != "111" and VIEWS[arm] != 40] + [
    ("100", "000"), ("101", "001"), ("110", "010"), ("D18T", "D18"),
    ("active", "uniform"), ("active", "111"), ("active", "011"), ("uniform", "111"),
    ("active_spread", "active"), ("active_spread", "111"), ("robust", "active"),
    ("robust", "active_spread"), ("robust", "111")]
WARM, N = 2, 12


def config(index):
    arm = ORDER[index]
    group = "d12" if arm in ("000", "001", "100", "101") else ("d18" if arm.startswith("D") else "s12")
    return group, bool(VIEWS[arm])


def block_path(index):
    return FOLDER / f"block{index}.json"


def save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)
        stream.write("\n")


def protocol():
    plan, lock = read(PLAN), read(LOCK)
    require(lock["protocol"] == digest(PLAN), "Timing requires both rounds frozen")
    for name, checksum in plan["files"].items():
        require(digest(ROOT / name) == checksum, "Changed upstream file: " + name)
    images = {"cvrg/" + row["name"]: row["sha256"]["test/rgb"] for row in read(AUDIT)["records"]}
    records, queue = lock["records"], plan["queue"]
    require(len(images) == 76 and set(images) == set(records) and len(set(queue)) == len(queue) == WARM + N
            and set(queue) <= set(images), "Timing membership drift")
    require(all(all(len(records[key]["native"][arm]) == 64 for arm in VIEWS) for key in images),
            "Incomplete native prediction lock")
    code = [Path(__file__), *(Path(__file__).with_name(name + ".py") for name in
            ("round48_49_infer", "round13_timing", "round15_energy", "round9_verify"))]
    return dict(plan=digest(PLAN), lock=digest(LOCK), audit=digest(AUDIT), heads=digest(HEADS),
                code={path.name: digest(path) for path in code}, queue=queue, rgb={key: images[key] for key in queue},
                order=ORDER, views=VIEWS, warm=WARM, repeats=2, pairs=[list(pair) for pair in PAIRS],
                scope="One decoded 1664x832 panorama to a native CPU mask, synchronized wall ms. "
                      "Include periodic resize, online visual inference, any selection, CLIP and native projection. "
                      "Only the required models and fixed prompts are resident. Adjacent identical model configurations "
                      "can share the worker. No cached features across calls. Verify every mask including warmups. "
                      "NVML device energy by block includes instrumentation without idle subtraction.",
                statistics="Mean of both repeats per image, shared paired multinomial image draws, seed 1234, "
                           "10000 draws, pointwise percentile 95% intervals. Speedup is reference over candidate. "
                           "Report energy per image by block and peak allocated memory across timed calls.")


def check_spec():
    spec = protocol()
    require(read(SPEC) == spec, "Changed timing inputs or methods")
    return spec


def measure_block(index, model, text, decoded, fit, records, own):
    from round13_timing import compute_pids
    from round15_energy import Counter
    from round48_49_infer import timed

    arm = ORDER[index]
    torch, cuda = model.t, model.t.cuda
    require((model.arm, text is not None) == config(index) and compute_pids() == own, "Shared or wrong device")
    cuda.synchronize()
    cuda.empty_cache()
    resident = cuda.memory_allocated()
    rows = []
    meter = Counter()
    try:
        for position, (key, rgb) in enumerate(decoded):
            cuda.synchronize()
            if position == WARM:
                require(compute_pids() == own, "GPU no longer exclusive")
                before = meter.read()
                started = time.perf_counter()
            cuda.reset_peak_memory_stats()
            tick = time.perf_counter()
            mask = timed(model, text, rgb, key, fit, arm)
            cuda.synchronize()
            ms = 1000 * (time.perf_counter() - tick)
            actual = sha256(mask.tobytes(order="C")).hexdigest()
            require(mask.shape == (832, 1664) and mask.dtype == np.uint8
                    and actual == records[key]["native"][arm], "Online mask drift: " + key + " " + arm)
            rows.append(dict(key=key, warm=position < WARM, sha=actual, ms=ms, tokens=sum(model.tokens),
                             allocated=cuda.max_memory_allocated(), reserved=cuda.max_memory_reserved()))
        elapsed = time.perf_counter() - started
        after = meter.read()
    finally:
        meter.close()
    require(compute_pids() == own and after > before, "Contended block or invalid NVML reading")
    save(block_path(index), dict(protocol=digest(SPEC), arm=arm, rows=rows, resident=resident,
         start_mj=before, stop_mj=after, elapsed_s=elapsed, device=cuda.get_device_name(),
         torch=str(torch.__version__), cuda=torch.version.cuda, clip=text.version if text else None))
    print("PASS cost", index, arm, "ms", round(np.mean([r["ms"] for r in rows[WARM:]]), 3), flush=True)


def worker(indices):
    import torch
    from PIL import Image
    from round13_timing import compute_pids
    from round48_49_infer import make

    spec = check_spec()
    require(not REPORT.exists() and len({config(i) for i in indices}) == 1, "Invalid worker")
    require(not compute_pids() and torch.cuda.device_count() == 1, "Exclusive single GPU required")
    decoded = []
    for key in spec["queue"]:
        path = RGB / Path(key).name
        require(digest(path) == spec["rgb"][key], "Changed RGB: " + key)
        with Image.open(path) as image:
            decoded.append((key, np.array(image.convert("RGB"))))
    fit = read(HEADS)["heads"][5]
    records = read(LOCK)["records"]
    with torch.no_grad():
        model, text = make(*config(indices[0]))
        torch.cuda.synchronize()
        own = compute_pids()
        require(len(own) == 1, "Unexpected GPU occupancy")
        for index in indices:
            measure_block(index, model, text, decoded, fit, records, own)


def summarize():
    spec = check_spec()
    records = read(LOCK)["records"]
    groups = {arm: [] for arm in VIEWS}
    environment, versions = set(), set()
    last = 0
    for index, arm in enumerate(ORDER):
        block = read(block_path(index))
        environment.add((block["device"], block["torch"], block["cuda"]))
        if block["clip"]:
            versions.add(block["clip"])
        group, with_text = config(index)
        require(block["protocol"] == digest(SPEC) and block["arm"] == arm and bool(block["clip"]) == with_text
                and block["stop_mj"] > block["start_mj"] >= last and block["elapsed_s"] > 0 and block["resident"] > 0
                and [row["key"] for row in block["rows"]] == spec["queue"], "Invalid timing block")
        last = block["stop_mj"]
        expected_reads = {"d12": 12 * 4096, "d18": 72 * 4096, "s12": 12 * 128}[group]
        for pos, row in enumerate(block["rows"]):
            require(row["warm"] == (pos < WARM) and row["sha"] == records[row["key"]]["native"][arm]
                    and row["tokens"] == expected_reads and row["reserved"] >= row["allocated"] > 0
                    and np.isfinite(row["ms"]) and row["ms"] > 0, "Unpaired timing row: " + arm)
        require(sum(row["ms"] for row in block["rows"][WARM:]) <= 1000 * block["elapsed_s"],
                "Block shorter than timed calls")
        groups[arm].append(block)
    require(len(environment) == len(versions) == 1, "Different runtime across blocks")
    stats, means = {}, {}
    for arm, blocks in groups.items():
        times = np.array([[row["ms"] for row in block["rows"][WARM:]] for block in blocks])
        require(times.shape == (2, N), "Unpaired timing repeats")
        means[arm] = weights(N) @ times.mean(0) / N
        rows = [row for block in blocks for row in block["rows"][WARM:]]
        energy = [(block["stop_mj"] - block["start_mj"]) / (1000 * N) for block in blocks]
        stats[arm] = dict(mean_ms=interval(means[arm]), p50_ms=float(np.median(times)),
                          p95_ms=float(np.percentile(times, 95)), block_ms=times.mean(1).tolist(),
                          resident_mib=max(b["resident"] for b in blocks) / 2**20,
                          peak_mib=max(row["allocated"] for row in rows) / 2**20,
                          reserved_mib=max(row["reserved"] for row in rows) / 2**20,
                          block_j=energy, joules=sum(energy) / 2, reads=rows[0]["tokens"],
                          calls=18 if arm.startswith("D") else 12, views=VIEWS[arm])
    pairs = {}
    for new, old in PAIRS:
        pairs[new + "-" + old] = dict(delta_ms=interval(means[new] - means[old]),
            speedup=interval(means[old] / means[new]),
            energy_saved_pct=100 * (1 - stats[new]["joules"] / stats[old]["joules"]),
            peak_saved_pct=100 * (1 - stats[new]["peak_mib"] / stats[old]["peak_mib"]))
    return dict(protocol=digest(SPEC), device=list(next(iter(environment))), clip=next(iter(versions)),
                blocks=[digest(block_path(i)) for i in range(len(ORDER))], arms=stats, pairs=pairs,
                faster_than_full={arm: pairs[arm + "-111"]["delta_ms"][2] < 0 for arm in ("active", "robust")})


def replay(actual, expected):
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(replay(value, expected[k]) for k, value in actual.items())
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(replay(a, b) for a, b in zip(actual, expected, strict=True))
    if isinstance(actual, float):
        return abs(actual - expected) < 1e-9
    return actual == expected


def run(stage):
    if stage == "measure":
        FOLDER.mkdir(exist_ok=True)
        if not SPEC.exists():
            save(SPEC, protocol())
        check_spec()
        require(not REPORT.exists(), "Existing measurements")
        pending = [i for i in range(len(ORDER)) if not block_path(i).exists()]
        require(not pending or pending == list(range(pending[0], len(ORDER))), "Blocks out of order")
        for _, indices in groupby(pending, config):
            subprocess.run([sys.executable, "-B", "-u", __file__, "worker", *map(str, indices)], check=True)
    report = summarize()
    if stage == "measure":
        save(REPORT, report)
    require(replay(report, read(REPORT)), "Cost replay changed")
    print("PASS", stage, "active-111", report["pairs"]["active-111"], "111-D18", report["pairs"]["111-D18"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("measure", "verify", "worker"))
    parser.add_argument("indices", type=int, nargs="*")
    args = parser.parse_args()
    if args.stage == "worker":
        worker(args.indices)
    else:
        run(args.stage)
