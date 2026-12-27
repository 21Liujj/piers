"""Image-only parallel inference for the I1/I2/I3 study. Never load label manifests."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/piers"), str(ROOT / "experiments/paper20261109/runtime")]
from full_model_semantic import SemanticEngine
from full_model_fusion import SOURCE_CLASSES, requested_probabilities

RUNS = ROOT.parent / "piers-main/runs"
SOURCE = RUNS / "I1-reliable-20261107_1535/source_calibration"
DENSE = RUNS / "DENSEPASS-PAIRED-COMPLETE-V3-20261109-r1"
PROTOCOL = ROOT / "configs/piers/paper20261109"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def infer(job):
    variant, rows, folder, shard, cache = job
    config = json.loads((PROTOCOL / "matrix.json").read_text())["variants"]
    alias = {"source": "original", "grid": "i2_uncertainty_only", "dispersed": "i2"}
    spec = config[alias.get(variant, variant)]
    os.environ.setdefault("PIERS_WEIGHTS_ROOT", str(ROOT.parent / "weights"))
    engine = SemanticEngine(ROOT, spec["memory"], spec["budget"], spec.get("memory_config"),
                            spec.get("strategy", "adaptive"))
    torch = engine.torch
    from study_controls import ReadTrace, observe_all
    trace = ReadTrace(engine, variant) if variant != "source" else None
    stats = []
    for row in rows:
        key, path = row["image_id"], Path(row["path"])
        if Path(key).name != key or sha(path) != row.get("RGB_sha256", row.get("input_sha256")):
            raise ValueError(f"Image changed: {key}")
        torch.cuda.reset_peak_memory_stats()
        if trace:
            trace.reset()
        probe = None
        if cache and variant in ("i3", "i2_i3"):
            probe = observe_all(engine, folder, cache, key, 1234+int(key.split("_")[-1]))
        probs, stored, audit = engine.predict(path, observation_probe=probe)
        if trace:
            cap = 32768 if engine.memory == "dense" else spec.get("memory_config", {}).get("budget", 1024)
            extra = audit.get("offline_probe", {}).get("extra_calls", 0)
            audit["trace"] = trace.summary(cap, engine.budget+extra)
        if audit["memory_audit"]["fallbacks"] or audit["ground_truth_reads"]:
            raise ValueError(f"Invalid inference: {key}")
        _, pred = requested_probabilities(probs, SOURCE_CLASSES)
        image = folder / f"{key}.png"
        Image.fromarray(pred).save(image)
        if cache:
            dest = cache / variant / f"{key}.npz"
            with dest.with_suffix(".tmp").open("wb") as f:
                np.savez(f, probs=probs, label=stored)
            dest.with_suffix(".tmp").replace(dest)
            audit["cache_sha256"] = sha(dest)
        audit.update(image_id=key, image_sha256=sha(path), prediction_sha256=sha(image),
                     peak_mib=torch.cuda.max_memory_allocated()/2**20, shard=shard)
        stats.append(audit)
        (folder / f"{key}.json").write_text(json.dumps(audit, indent=2))
        if len(stats) == 1 or len(stats) % 10 == 0:
            print(variant, shard, len(stats), "/", len(rows), key, round(audit["peak_mib"]), flush=True)
    return len(stats)


def run(args):
    out = args.out.resolve()
    if not out.is_relative_to(ROOT / "runs") or args.workers < 1:
        raise ValueError("Use a new study runs directory and a positive worker count")
    out.mkdir(parents=True, exist_ok=False)
    jobs = []
    manifests = {}
    for name in args.variants:
        manifest = SOURCE / "manifests/source_all306.json" if name == "source" else DENSE / "inputs/manifest.json"
        rows = json.loads(manifest.read_text())["images"]
        if args.limit:
            rows = rows[:args.limit]
        if not rows or len({r["image_id"] for r in rows}) != len(rows):
            raise ValueError("Empty or duplicate inputs")
        manifests[name] = sha(manifest)
        folder = out / name
        folder.mkdir()
        if args.cache:
            (args.cache / name).mkdir(parents=True, exist_ok=False)
            if name in ("i3", "i2_i3"):
                (args.cache / json.loads((PROTOCOL / "matrix.json").read_text())["variants"][name]["memory"]).mkdir()
        shards = min(len(rows), max(1, args.workers // len(args.variants)))
        jobs.extend((name, rows[j::shards], folder, j, args.cache) for j in range(shards))
    protocol = dict(manifests=manifests, limit=args.limit, workers=args.workers, jobs=len(jobs),
                    script=sha(Path(__file__)), engine=sha(ROOT / "scripts/piers/full_model_semantic.py"),
                    matrix=sha(PROTOCOL / "matrix.json"), controls=sha(Path(__file__).with_name("study_controls.py")),
                    parallel_accuracy_only=True)
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2))
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=1) as pool:
        total = sum(pool.map(infer, jobs))
    print("DONE", total, round(time.monotonic()-start, 2), flush=True)
    (out / "complete.json").write_text(json.dumps(dict(images=total, wall_s=time.monotonic()-start)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    run(parser.parse_args())
