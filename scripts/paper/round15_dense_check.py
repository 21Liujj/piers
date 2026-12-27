"""Check the memory-optimized dense control against all original SPAN8 hard predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np
from round13_indoor import ROOT, STAGE1, LORA, digest, read, save, require
from round15_ablate import conventional, TOKENS

OUT = ROOT / "runs/round15/dense_check"


def worker(job):
    import torch
    from indoor_matched_semantic import IndoorSemanticEngine
    rows, weights, images = job
    s = IndoorSemanticEngine(weights, "dense", 0)
    require(s.lora_sha256 == LORA and not s.model.training, "Unexpected weights")
    records = []
    with torch.no_grad():
        for j, row in enumerate(rows):
            key = row["key"]
            path = images / (key + ".png")
            require(digest(path) == row["rgb"], "Different source")
            y, _ = conventional(s, "d18_both", path, torch)
            require(sum(s.trace) == TOKENS["d18_both"] and not s.audit["fallbacks"]
                    and y.shape == (512,1024) and y.dtype == np.uint8, "Dense trace")
            records.append(dict(key=key, sha=sha256(y.tobytes()).hexdigest()))
            if j % 16 == 0:
                print("Dense check", j+1, len(rows), flush=True)
    return records


def check(root, report):
    runs = root / "round15"
    target = root / "round14/original/frozen.json"
    expected = read(target)["records"]
    src = runs / "ring/protocol.json"
    ids = [r["key"] for r in read(src)["rows"]]
    require(report["code"] == digest(__file__) and
            report["ablate"] == digest(Path(__file__).with_name("round15_ablate.py"))
            and report["original"] == digest(target) and report["inputs"] == digest(src)
            and report["checkpoint"] == STAGE1 and report["lora"] == LORA
            and len(ids) == len(set(ids)) == 373 and [r["key"] for r in expected] == ids
            and [r["key"] for r in report["records"]] == ids, "Cohort or code drift")
    changed = [r["key"] for r, old in zip(report["records"], expected) if r["sha"] != old["sha"]]
    print(len(ids), "images,", len(changed), "different class maps", changed[:3], flush=True)
    require(not changed, "Dense control is not equivalent on this cohort")


def run(opt):
    if opt.mode == "verify":
        base = ROOT / "results"
        return check(base, read(base / "round15/dense_check/frozen.json"))
    require(opt.images and opt.weights and digest(opt.weights) == STAGE1, "Inputs")
    base = ROOT / "runs"
    src = base / "round15/ring/protocol.json"
    rows = read(src)["rows"]
    OUT.mkdir(parents=True, exist_ok=False)
    n = opt.workers
    with ProcessPoolExecutor(n) as pool:
        batches = pool.map(worker, [(rows[j::n], opt.weights, opt.images) for j in range(n)])
        by_id = {r["key"]:r for batch in batches for r in batch}
    report = dict(code=digest(__file__), ablate=digest(Path(__file__).with_name("round15_ablate.py")),
                  workers=n, inputs=digest(src), checkpoint=STAGE1, lora=LORA,
                  original=digest(base / "round14/original/frozen.json"),
                  records=[by_id[r["key"]] for r in rows])
    save(OUT / "frozen.json", report)
    check(base, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["run", "verify"])
    p.add_argument("--images", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--workers", type=int, default=8)
    run(p.parse_args())
