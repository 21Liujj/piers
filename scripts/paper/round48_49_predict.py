"""Lock both CVRG-Pano experiments together and generate their label-free predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image

import round48_49_infer as api
from round11_active import ROOT, digest, read, require
from round13_timing import compute_pids
from round44_joint import fingerprint

PUBLIC = ROOT / "results/round48_49/cvrg"
OUT = ROOT / "runs/round48_49/cvrg"
SPEC = PUBLIC / "protocol.json"
LOCK = PUBLIC / "predictions.json"
DATA = ROOT.parent / "data_extra/CVRG-Pano/test/rgb"
INTAKE = ROOT / "results/round47/cvrg_intake"
HISTORY = ROOT / "results/round44/joint_system/protocol.json"
DESIGN_SHA = "67284ffe8123fbfc"
ARMS = sum(api.GROUPS.values(), [])


def write(path, data):
    with path.open("x", encoding="utf8") as stream:
        json.dump(data, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


def protocol():
    study = PUBLIC / "design.json"
    require(digest(study).startswith(DESIGN_SHA) and len(set(ARMS)) == len(ARMS) == 38, "Plan or arm drift")
    require(api.selftest(), "Pixel center test failed")
    source = read(HISTORY)
    require(digest(HISTORY) == "11951ce9da2544ab4be609050fd74672b6bfcf354b36c63b12aa615aa93c3432",
            "Source protocol changed")
    require(source["heads"] == digest(api.oof.MODEL) and source["clip"] == api.cost.clip.WEIGHTS and
            source["checkpoint"] == api.cost.visual.CHECKPOINT, "Changed checkpoints")
    require(api.cost.joint.EXPECTED == digest(api.cost.joint.DESIGN) and
            api.demand.EXPECTED == digest(api.demand.DESIGN) and
            api.propagate.EXPECTED == digest(api.propagate.DESIGN), "Changed policy")
    fit = read(api.oof.MODEL)["heads"][5]
    train = {row["key"] for row in source["inputs"] if row["part"] == "dense"}
    require(len(fit["train"]) == len(train) == 100 and train == set(fit["train"]), "Not the all-source head")
    require(digest(INTAKE / "audit.json") == "b7cfc26ba6e74422172ff2f8208465a2240e9718e68690bf49c55701e2dbbae6",
            "Intake changed")
    audit = read(INTAKE / "audit.json")
    inputs = {"cvrg/" + row["name"]: row["sha256"]["test/rgb"] for row in audit["records"]}
    keys = [f"cvrg/img-{i}.png" for i in read(INTAKE / "design.json")["test_ids"]]
    require(keys == list(inputs) and len(keys) == 76 and not train.intersection(keys), "CVRG membership")
    queue = sorted(keys, key=lambda key: sha256(("timing48/" + key).encode()).digest())[:14]
    paths = [study, HISTORY, api.oof.MODEL, api.cost.joint.DESIGN, api.demand.DESIGN, api.propagate.DESIGN,
             INTAKE / "audit.json", INTAKE / "design.json", ROOT / "configs/piers/cvrg_pano_candidate.json",
             ROOT / "configs/piers/paper20261109/tasks.json", ROOT / "scripts/piers/full_model_semantic.py"]
    folder = Path(__file__).resolve().parent
    for name, value in source["code"].items():
        require(digest(folder / name) == value, name + " drifted from R44")
        paths.append(folder / name)
    names = ("9_verify 9_i2_rope 11_active 11_lite 11_orbit 11_cyclic 13_timing 15_energy "
             "28_grid_extract 44_cost 44_counts 44_score 45_demand 45_counts 45_score 46_propagate "
             "47_cvrg 48_49_infer 48_49_predict").split()
    paths += [folder / ("round" + name + ".py") for name in names]
    files = {path.relative_to(ROOT).as_posix(): digest(path) for path in paths}
    require(audit["mapping"] == files["configs/piers/cvrg_pano_candidate.json"] and
            audit["tasks"] == files["configs/piers/paper20261109/tasks.json"] and
            audit["script"] == files["scripts/paper/round47_cvrg.py"] and
            audit["design"] == digest(INTAKE / "design.json"), "R47 provenance")
    return dict(files=files, groups=api.GROUPS, arms=ARMS, inputs=inputs, head=5, alpha=fit["alpha"],
                beta=fit["beta"], clip=source["clip"], checkpoint=source["checkpoint"], queue=queue,
                calls_per_image=12 * 4 + 18, clip_views_per_image=3 * 160 + 3 * 40)


def verify():
    spec = protocol()
    lock = read(LOCK)
    require(read(SPEC) == spec and lock["protocol"] == digest(SPEC), "Different prediction protocol")
    require(list(lock["records"]) == list(spec["inputs"]), "Incomplete sample")
    for key, row in lock["records"].items():
        for field in ("sha", "native"):
            require(set(row[field]) == set(ARMS) and all(len(bytes.fromhex(h)) == 32 for h in row[field].values()),
                    "Incomplete output lock")
        counts = np.array(row["counts"])
        require(counts.shape == (5, 32) and counts.min() >= 0 and counts.max() <= 5120, "Wrong coverage")
        for policy in api.demand.POLICIES:
            require(api.demand.select(key, policy, counts).tolist() == row["columns"][policy], "Selection drift")
        require(0 <= row["robust"] <= row["proposals"], "Propagation counts")
    print("PASS prediction lock", len(spec["inputs"]), "images", len(ARMS), "decisions per image")


def worker(group, tasks):
    fit = read(api.oof.MODEL)["heads"][5]
    model, text = api.make(group)
    outputs = {}
    for key, expected in tasks:
        file = DATA / Path(key).name
        require(digest(file) == expected, "RGB changed " + key)
        with Image.open(file) as im:
            rgb = np.array(im.convert("RGB"))
        masks, diag = api.predict(model, text, group, rgb, key, fit)
        hashes = {name: fingerprint(mask) for name, mask in masks.items()}
        native = {name: sha256(api.native(mask).tobytes()).hexdigest() for name, mask in masks.items()}
        path = OUT / group / (file.stem + ".npz")
        with path.open("xb") as stream:
            np.savez_compressed(stream, **masks)
        outputs[key] = (hashes, native, diag)
    return outputs


def sample(start):
    line = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                    "--format=csv,noheader,nounits"], text=True)
    gpu, mib = map(int, line.split(","))
    return dict(seconds=round(time.monotonic() - start, 2), gpu_percent=gpu, used_mib=mib,
                completed=sum(1 for _ in OUT.glob("*/*.npz")))


def predict(workers):
    require(not compute_pids() and not LOCK.exists() and not OUT.exists(), "GPU occupied or existing run")
    spec = protocol()
    require(len(workers) == 3 and min(workers) >= 1 and sum(workers) <= 18, "Worker count")
    if not SPEC.exists():
        write(SPEC, spec)
    require(read(SPEC) == spec, "Protocol drift")
    print("FROZEN", digest(SPEC), "groups", workers, flush=True)
    rows = list(spec["inputs"].items())
    records = {key: dict(sha={}, native={}) for key, _ in rows}
    jobs = []
    for group, count in zip(api.GROUPS, workers, strict=True):
        (OUT / group).mkdir(parents=True, exist_ok=False)
        jobs.extend((group, rows[i::count]) for i in range(count))
    samples = []
    start = time.monotonic()
    with ProcessPoolExecutor(sum(workers)) as pool:
        pending = {pool.submit(worker, group, tasks) for group, tasks in jobs}
        while pending:
            done, pending = wait(pending, timeout=4)
            samples.append(sample(start))
            print("GPU", *samples[-1].values(), flush=True)
            for future in done:
                for key, (hashes, native, diag) in future.result().items():
                    row = records[key]
                    require(not row["sha"].keys() & hashes.keys(), "Duplicate prediction")
                    row["sha"].update(hashes)
                    row["native"].update(native)
                    row.update(diag)
    require(read(SPEC) == protocol() and all(set(row["sha"]) == set(ARMS) for row in records.values()),
            "Incomplete run or protocol change")
    write(LOCK, dict(protocol=digest(SPEC), records=records, workers=workers,
                     elapsed_s=round(time.monotonic() - start, 3), samples=samples))
    verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check", "predict", "verify"])
    parser.add_argument("--workers", type=int, nargs=3, default=[5, 4, 7], metavar=("D12", "D18", "S12"))
    args = parser.parse_args()
    if args.stage == "predict":
        predict(args.workers)
    elif args.stage == "verify":
        verify()
    else:
        print("PASS preflight", len(protocol()["inputs"]), "images")
