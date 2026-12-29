"""Post-hoc deployment check on the locked CVRG R49 queue, separate from the R50 diagnostics."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

import round50_predict as exp
from round11_active import read, digest, require
from round13_timing import compute_pids
from round15_energy import Counter
from round9_verify import interval, weights

ARMS = ["ca128", "tile128", "all4096"]
ORDER = ARMS + ARMS[::-1]
SPEC = exp.PUBLIC / "timing_plan.json"
REPORT = exp.PUBLIC / "timing.json"


def plan():
    queue = read(exp.base.SPEC)["queue"]
    require(len(set(queue)) == 14 and read(exp.LOCK)["protocol"] == digest(exp.SPEC), "Queue or lock")
    return dict(queue=queue, order=ORDER, warm=2, code=digest(Path(__file__)), lock=digest(exp.LOCK),
                original=digest(exp.base.SPEC), inference=digest(Path(exp.api.__file__)),
                scoring=digest(exp.PUBLIC / "metrics.json"), meter=digest(Path(__file__).with_name("round15_energy.py")),
                scope="Exploratory cost check chosen after quality results. Three 12-window circular policies, "
                "all using 160 online CLIP views. Fresh process per block. No shared encoder outputs or diagnostic "
                "hooks. Exclusive GPU, models resident. Decoded RGB through synchronized native CPU labels. "
                "NVML block mJ includes hash checks, no idle subtraction. Two repeats, paired by 12 timed images, "
                "10000 bootstrap draws seed 1234. C-order canonical outputs checked against R50 including warmups.")


def tile(memory_tokens, rare_class_mask_hw, quota, rare_reserve_ratio=.15, base_score=None):
    import torch
    require(quota == 128 and base_score.shape == (4096,), "Shape drift")
    blocks = torch.arange(4096, device=base_score.device).reshape(8, 8, 16, 4)
    tiles = blocks.permute(0, 2, 1, 3).reshape(128, 32)
    local = base_score.float()[tiles].argmax(1, keepdim=True)
    return tiles.gather(1, local).flatten().sort().values, False


def block(i):
    import torch
    spec = plan()
    require(spec == read(SPEC) and not compute_pids() and torch.cuda.device_count() == 1, "Exclusive device")
    arm = ORDER[i]
    old = arm == "all4096"
    mask_hash = read(exp.LOCK)["records"]
    files = read(exp.base.SPEC)["inputs"]
    decoded = []
    for key in spec["queue"]:
        path = exp.base.DATA / Path(key).name
        require(digest(path) == files[key], "Image drift")
        with Image.open(path) as image:
            decoded.append((key, np.array(image.convert("RGB"))))
    fit = read(exp.api.oof.MODEL)["heads"][5]
    model, text = exp.api.make("d12" if old else "s12")
    if arm == "tile128":
        model.bank.sparse_retriever._class_aware_selection = tile
    cuda = torch.cuda
    cuda.synchronize()
    cuda.empty_cache()
    resident = cuda.memory_allocated()
    own = compute_pids()
    require(len(own) == 1, "GPU shared")
    readings = []
    meter = Counter()
    try:
        with torch.no_grad():
            for j, (key, rgb) in enumerate(decoded):
                cuda.synchronize()
                if j == 2:
                    require(compute_pids() == own, "Contended GPU")
                    before = meter.read()
                cuda.reset_peak_memory_stats()
                tick = time.perf_counter()
                canonical = exp.api.cost.infer(model, text, "101" if old else "111", exp.api.canonical(rgb), fit)
                labels = exp.api.native(canonical)
                cuda.synchronize()
                ms = (time.perf_counter() - tick) * 1000
                signature = exp.fingerprint(canonical)
                require(labels.shape == (832, 1664) and
                        signature == mask_hash[key]["sha"][exp.ARMS.index(arm)][1], "Mask mismatch")
                readings.append(dict(key=key, warm=j < 2, sha=signature, ms=ms, peak=cuda.max_memory_allocated(),
                                     native=sha256(labels.tobytes()).hexdigest(), tokens=sum(model.tokens)))
            after = meter.read()
    finally:
        meter.close()
    require(own == compute_pids() and after > before, "Energy or device")
    exp.write(exp.OUT / f"block{i}.json", dict(arm=arm, device=cuda.get_device_name(), resident=resident,
              start_mj=before, stop_mj=after, spec=digest(SPEC), rows=readings, torch=str(torch.__version__),
              cuda=torch.version.cuda, clip=text.version))
    print("PASS block", i, arm, flush=True)


def summarize(blocks):
    spec = plan()
    require(spec == read(SPEC) and len(blocks) == 6, "Plan drift")
    lock = read(exp.LOCK)["records"]
    prior = read(exp.base.LOCK)["records"]
    require(len({(r["torch"], r["cuda"], r["device"], r["clip"]) for r in blocks}) == 1, "Runtime drift")
    prev = 0
    for i, b in enumerate(blocks):
        arm = ORDER[i]
        require(b["spec"] == digest(SPEC) and b["arm"] == arm and b["stop_mj"] > b["start_mj"] >= prev and
                [r["key"] for r in b["rows"]] == spec["queue"], "Block order")
        prev = b["stop_mj"]
        for j, r in enumerate(b["rows"]):
            key = r["key"]
            require(r["sha"] == lock[key]["sha"][exp.ARMS.index(arm)][1] and r["warm"] == (j < 2)
                    and r["tokens"] == 12 * exp.BUDGET[arm] and r["ms"] > 0 and r["peak"] >= b["resident"] > 0
                    and r["native"] == blocks[5-i]["rows"][j]["native"], "Timing record drift")
            if arm != "tile128":
                require(r["native"] == prior[key]["native"]["111" if arm == "ca128" else "101"], "R49 drift")
    stats, means, pairs = {}, {}, {}
    for i, arm in enumerate(ARMS):
        pair = (blocks[i], blocks[5-i])
        ms = np.array([[r["ms"] for r in b["rows"][2:]] for b in pair])
        means[arm] = weights(12) @ ms.mean(0) / 12
        joules = [(b["stop_mj"] - b["start_mj"]) / 12000 for b in pair]
        stats[arm] = dict(ms=interval(means[arm]), p95=float(np.percentile(ms, 95)),
                          repeats_ms=ms.mean(1).tolist(), joules=sum(joules)/2, repeats_j=joules,
                          peak_mib=max(r["peak"] for b in pair for r in b["rows"][2:]) / 2**20)
    for arm in ("ca128", "all4096"):
        pairs["tile128-" + arm] = dict(delta_ms=interval(means["tile128"] - means[arm]),
            energy_saved_pct=100 * (1 - stats["tile128"]["joules"]/stats[arm]["joules"]))
    return dict(arms=stats, pairs=pairs)


def run(stage):
    exp.verify()
    if stage == "measure":
        require(not REPORT.exists(), "Existing cost")
        if not SPEC.exists():
            exp.write(SPEC, plan())
        require(read(SPEC) == plan(), "Plan drift")
        paths = [exp.OUT / f"block{i}.json" for i in range(6)]
        for i, p in enumerate(paths):
            if not p.exists():
                require(not any(q.exists() for q in paths[i:]), "Missing block")
                subprocess.run([sys.executable, "-Bu", __file__, "block", "--index", str(i)], check=True)
        blocks = list(map(read, paths))
        exp.write(REPORT, dict(blocks=blocks, **summarize(blocks)))
    from round50_decompose import compare
    data = read(REPORT)
    result = summarize(data["blocks"])
    require(compare(result, {k: data[k] for k in result}), "Timing replay")
    print("PASS", stage, result["pairs"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("block", "measure", "verify"))
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    if args.stage == "block":
        block(args.index)
    else:
        run(args.stage)
