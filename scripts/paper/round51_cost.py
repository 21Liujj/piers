"""R51 supplementary online timing on the R49 queue. No cross-request encoder reuse."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import time

import numpy as np
from PIL import Image

import round51_predict as exp
from round50_cost import tile
from round11_active import read, digest, require
from round13_timing import compute_pids
from round15_energy import Counter
from round9_verify import interval, weights

ARMS = ["ca128", "tile128", "tileEntP", "guard"]
ORDER = ARMS + ARMS[::-1]
SPEC = exp.PUBLIC / "timing_plan.json"
REPORT = exp.PUBLIC / "timing.json"


def plan():
    queue = read(exp.prev.base.SPEC)["queue"]
    require(len(set(queue)) == 14 and read(exp.LOCK)["protocol"] == digest(exp.SPEC), "Queue or lock")
    return dict(queue=queue, order=ORDER, warm=2, code=digest(Path(__file__)), lock=digest(exp.LOCK),
                original=digest(exp.prev.base.SPEC), inference=digest(Path(exp.api.__file__)),
                selector=digest(Path(__file__).with_name("round50_cost.py")), meter=digest(Path(__file__).with_name("round15_energy.py")),
                scope="Supplemental four-arm online cost check designed before scoring. Circular histories, "
                "all using 160 online CLIP views. Fresh process per block. No between-image reuse or diagnostic "
                "hooks. Guard shares RGB features and CLIP within image across two histories. Exclusive GPU, models resident. Decoded RGB through synchronized native CPU labels. "
                "NVML block mJ includes hash checks, no idle subtraction. Two repeats, paired by 12 timed images, "
                "10000 bootstrap draws seed 1234. C-order canonical outputs checked against R51 including warmups.")


def protected(memory_tokens, rare_class_mask_hw, quota, rare_reserve_ratio=.15, base_score=None):
    import torch
    require(quota == 128 and base_score.shape == (4096,), "Shape drift")
    tiles = torch.arange(4096, device=base_score.device).reshape(8, 8, 16, 4).permute(0, 2, 1, 3).reshape(128, 32)
    score = base_score.float()[tiles]
    values, idx = score.masked_fill(~(rare_class_mask_hw.reshape(-1)[tiles] > 0), -torch.inf).max(1)
    selected = values.argsort(descending=True, stable=True)[:19]
    priority = torch.zeros_like(values, dtype=torch.bool).scatter_(0, selected, True) & values.isfinite()
    which = torch.where(priority, idx, score.argmax(1))
    return tiles.gather(1, which[:, None]).flatten().sort().values, False


def infer(model, text, image, fit, arm):
    cost = exp.api.cost
    if arm != "guard":
        prediction = cost.infer(model, text, "111", image, fit)
        return prediction, sum(model.tokens)
    # The two-pass screen shares one CLIP batch and the 12 identical RGB encodings within this request.
    enc = model.model.encoder
    cache = SimpleNamespace(t=model.t, encoder=enc.forward, index=0, windows=[])
    retriever = model.bank.sparse_retriever
    default = retriever._class_aware_selection
    enc.forward = lambda x: exp.prev.Probe.shared(cache, x)
    try:
        word = text.encode(model.t, image)
        output, tokens = [], 0
        for policy in (default, tile):
            retriever._class_aware_selection = policy
            cache.index = 0
            scores = cost.visual_scores(model, image, "011")
            output.append(exp.api.corrected(cost.quantize(scores), word, fit)[1])
            require(len(cache.windows) == cache.index == 12, "Wrong window reuse")
            tokens += sum(model.tokens)
    finally:
        enc.forward = cache.encoder
        retriever._class_aware_selection = default
        cache.windows.clear()
    return exp.guard(output[0], output[1], "cvrg"), tokens


def block(i):
    import torch
    spec = plan()
    require(spec == read(SPEC) and not compute_pids() and torch.cuda.device_count() == 1, "Exclusive device")
    arm = ORDER[i]
    mask_hash = read(exp.LOCK)["records"]
    files = read(exp.prev.base.SPEC)["inputs"]
    decoded = []
    for key in spec["queue"]:
        path = exp.prev.base.DATA / Path(key).name
        require(digest(path) == files[key], "Image drift")
        with Image.open(path) as image:
            decoded.append((key, np.array(image.convert("RGB"))))
    fit = read(exp.api.oof.MODEL)["heads"][5]
    model, text = exp.api.make("s12")
    if arm in ("tile128", "tileEntP"):
        model.bank.sparse_retriever._class_aware_selection = tile if arm == "tile128" else protected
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
                canonical, tokens = infer(model, text, exp.api.canonical(rgb), fit, arm)
                labels = exp.api.native(canonical)
                cuda.synchronize()
                ms = (time.perf_counter() - tick) * 1000
                signature = exp.fingerprint(canonical)
                require(labels.shape == (832, 1664) and
                        signature == mask_hash[key]["sha"][exp.ARMS.index(arm)][1], "Mask mismatch")
                readings.append(dict(key=key, warm=j < 2, sha=signature, ms=ms, peak=cuda.max_memory_allocated(),
                                     native=sha256(labels.tobytes()).hexdigest(), tokens=tokens))
            after = meter.read()
    finally:
        meter.close()
    require(own == compute_pids() and after > before, "Energy or device")
    exp.write(exp.OUT.parent / f"cost{i}.json", dict(arm=arm, device=cuda.get_device_name(), resident=resident,
              start_mj=before, stop_mj=after, spec=digest(SPEC), rows=readings, torch=str(torch.__version__),
              cuda=torch.version.cuda, clip=text.version))
    print("PASS block", i, arm, flush=True)


def summarize(blocks):
    spec = plan()
    require(spec == read(SPEC) and len(blocks) == len(ORDER), "Plan drift")
    lock = read(exp.LOCK)["records"]
    prior = read(exp.prev.base.LOCK)["records"]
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
                    and r["tokens"] == 1536 * (2 if arm == "guard" else 1) and r["ms"] > 0 and r["peak"] >= b["resident"] > 0
                    and r["native"] == blocks[-1-i]["rows"][j]["native"], "Timing record drift")
            if arm == "ca128":
                require(r["native"] == prior[key]["native"]["111"], "R49 drift")
    stats, means, pairs = {}, {}, {}
    for i, arm in enumerate(ARMS):
        pair = (blocks[i], blocks[-1-i])
        ms = np.array([[r["ms"] for r in b["rows"][2:]] for b in pair])
        means[arm] = weights(12) @ ms.mean(0) / 12
        joules = [(b["stop_mj"] - b["start_mj"]) / 12000 for b in pair]
        stats[arm] = dict(ms=interval(means[arm]), p95=float(np.percentile(ms, 95)),
                          repeats_ms=ms.mean(1).tolist(), joules=sum(joules)/2, repeats_j=joules,
                          peak_mib=max(r["peak"] for b in pair for r in b["rows"][2:]) / 2**20)
    for arm in ARMS[1:]:
        pairs[arm + "-ca128"] = dict(delta_ms=interval(means[arm] - means["ca128"]),
            energy_saved_pct=100 * (1 - stats[arm]["joules"]/stats["ca128"]["joules"]))
    return dict(arms=stats, pairs=pairs)


def run(stage):
    exp.verify()
    if stage == "measure":
        require(not REPORT.exists(), "Existing cost")
        if not SPEC.exists():
            exp.write(SPEC, plan())
        require(read(SPEC) == plan(), "Plan drift")
        paths = [exp.OUT.parent / f"cost{i}.json" for i in range(len(ORDER))]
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
