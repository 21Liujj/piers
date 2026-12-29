"""Freeze RGB-only PalmCity predictions from the unchanged R44/R45 policies of R49."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait
from hashlib import sha256
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image

import round48_49_infer as api
import round48_49_predict as base
import round52_intake as intake
from round11_active import ROOT, digest, read, require
from round13_timing import compute_pids
from round44_joint import fingerprint

PUBLIC = intake.PUBLIC
SPEC = PUBLIC / "protocol.json"
LOCK = PUBLIC / "predictions.json"
OUT = ROOT / "runs/round52/pred"
POLICIES = ("active", "uniform")
ARMS = ["000", "001", "010", "011", "100", "101", "110", "111", *POLICIES, "D18", "D18T"]
GROUPS = {
    "d12": ["000", "001", "100", "101"],
    "d18": ["D18", "D18T"],
    "s12": ["010", "011", "110", "111", *POLICIES],
}
PAIRS = {
    "d12": [("000", "100"), ("001", "101")],
    "d18": [("D18", "D18T")],
    "s12": [("010", "110"), ("011", "111")],
}
ROWS = (2 * np.arange(512) + 1) * 400 // (2 * 512)
COLS = 2 * np.arange(1024) + 1


def canonical(rgb):
    """Full ERP, exactly eight wrapped native columns for each 16-column margin."""
    require(rgb.shape == (512, 1024, 3) and rgb.dtype == np.uint8, "Expected native PalmCity RGB")
    padded = np.pad(rgb, ((0, 0), (8, 8), (0, 0)), mode="wrap")
    resized = Image.fromarray(padded).resize((2080, 400), Image.Resampling.BICUBIC)
    return np.asarray(resized)[:, 16:-16].copy()


def native(mask):
    """Cell containing each native pixel center. Boundary ties use the right cell."""
    require(mask.shape == (400, 2048) and mask.dtype == np.uint8, "Expected canonical uint8 mask")
    return mask[ROWS[:, None], COLS]


def selftest():
    rng = np.random.default_rng(1234)
    rgb = rng.integers(256, size=(512, 1024, 3), dtype=np.uint8)
    image = canonical(rgb)
    mask = rng.integers(13, size=(400, 2048), dtype=np.uint8)
    labels = native(mask)
    y = np.floor((np.arange(512) + .5) * 400 / 512).astype(int)
    x = np.floor((np.arange(1024) + .5) * 2048 / 1024).astype(int)
    require(np.array_equal(labels, mask[np.ix_(y, x)]) and image.shape == (400, 2048, 3),
            "Native center mapping")
    for shift in (1, 8, 512):
        require(np.array_equal(canonical(np.roll(rgb, shift, 1)), np.roll(image, 2 * shift, 1)),
                "Periodic RGB resampling")
        require(np.array_equal(native(np.roll(mask, 2 * shift, 1)), np.roll(labels, shift, 1)),
                "Periodic label projection")


def protocol():
    selftest()
    require(digest(base.SPEC) == "af27ffc6c94e34b8123fa9f056206a6d599d90a841cfb91050b79dab2aa8f32e"
            and read(base.SPEC) == base.protocol(), "R49 protocol drift")
    prior = read(base.SPEC)
    intake.verify()
    design = read(intake.DESIGN)
    records = read(intake.REPORT)["records"]
    inputs = {row["key"]: row["rgb"] for row in records}
    require(len(records) == len(inputs) == 84 and list(inputs) == design["val"]
            and not set(inputs).intersection(design["train"]), "PalmCity split drift")
    require(design["arms"] == ARMS and sorted(sum(GROUPS.values(), [])) == sorted(ARMS)
            and all(set(arms) <= set(api.GROUPS[g]) for g, arms in GROUPS.items()), "Arm drift")
    core = ROOT / "third_party/effective_omnisam"
    paths = [intake.DESIGN, intake.REPORT, Path(intake.__file__).resolve(), Path(__file__).resolve(),
             base.SPEC, api.oof.MODEL, core / "model/modules/sparse_memory_retriever.py",
             core / "model/memory_bank.py", core / "model/model.py", core / "sam/sam_lora_image_encoder.py",
             ROOT / "experiments/paper20261109/runtime/i1_runtime.py", ROOT / "scripts/paper/study_inference.py"]
    files = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    return dict(files=files, groups=GROUPS, arms=ARMS, inputs=inputs, head=prior["head"],
                alpha=prior["alpha"], beta=prior["beta"], clip=prior["clip"], checkpoint=prior["checkpoint"],
                rgb="PIL bicubic 1024x512 + wrap 8 each side -> 2080x400 then trim 16 each side",
                native="y=floor((y+0.5)*400/512), x=2*x+1", selection_key="bare filename stem",
                calls_per_image=4 * 12 + 18, clip_views_per_image=3 * 160 + 2 * 40)


def budget(torch, logits, image, text, fit, key, masks, check):
    """Use independent 40-crop batches. No full-grid text is passed into this function."""
    raw = masks["011"]
    possible = api.demand.possible(torch, logits, fit)
    counts = api.demand.cell_counts(possible)
    bound = possible.cpu().numpy()
    choices = {arm: api.demand.select(key, arm, counts) for arm in POLICIES}
    for arm, columns in choices.items():
        if arm == "active":
            word, _ = api.propagate.encode(torch, text, image, columns)
            if check:
                ref = api.demand.encode(torch, text, image, columns, check=True)
                require(torch.equal(word, ref), "Active CLIP grid differs from R45")
                del ref
        else:
            word = api.demand.encode(torch, text, image, columns, check=check)
        spread = api.corrected(logits, word, fit)[1]
        require(not ((spread != raw) & ~bound).any(), "Edit outside R45 bound")
        masks[arm] = np.where(api.demand.write_mask(columns), spread, raw)
        del word
    return dict(counts=counts.tolist(), columns={arm: cols.tolist() for arm, cols in choices.items()})


def infer(model, text, rgb, key, fit, check):
    """Share only identical visual and full-text calls; audit standalone paths on training RGB."""
    group, torch = model.arm, model.t
    image = canonical(rgb)
    masks, diag = {}, {}
    with torch.no_grad():
        full = text.encode(torch, image)
        for off, on in PAIRS[group]:
            scores = api.cost.visual_scores(model, image, off)
            require(bool(torch.isfinite(scores).all() & (scores.sum(0).min() > 0)), "Invalid visual posterior")
            logits = api.cost.quantize(scores)
            del scores
            masks[off], masks[on] = api.corrected(logits, full, fit)
            if off == "011":
                diag = budget(torch, logits, image, text, fit, key, masks, check)
            del logits
        del full
        require(set(masks) == set(GROUPS[group]), "Missing or extra policies")
        if check:
            for arm, mask in masks.items():
                if arm in POLICIES:
                    reference = api.demand.infer(model, text, image, key, fit, arm)
                else:
                    encoder = text if arm[0] == "1" or arm == "D18T" else None
                    reference = api.cost.infer(model, encoder, arm, image, fit)
                require(np.array_equal(reference, mask), "Standalone path mismatch: " + arm)
    return {name: masks[name] for name in GROUPS[group]}, diag


def worker(group, tasks, smoke=False):
    fit = read(api.oof.MODEL)["heads"][5]
    model, text = api.make(group)
    outputs = {}
    split = "train" if smoke else "val"
    for key, expected in tasks:
        path = intake.DATA / "images" / split / (key + ".png")
        require(digest(path) == expected, "RGB changed " + key)
        with Image.open(path) as image:
            rgb = np.array(image.convert("RGB"))
        masks, diag = infer(model, text, rgb, key, fit, smoke)
        hashes = {name: fingerprint(mask) for name, mask in masks.items()}
        projected = {name: sha256(native(mask).tobytes()).hexdigest() for name, mask in masks.items()}
        if smoke:
            print("PASS standalone", key, group, list(hashes), "peak reserved MiB",
                  model.t.cuda.max_memory_reserved() >> 20, flush=True)
        else:
            with (OUT / group / (key + ".npz")).open("xb") as stream:
                np.savez_compressed(stream, **masks)
        outputs[key] = (hashes, projected, diag)
    return outputs


def audit(inputs, records):
    require(list(records) == list(inputs), "Incomplete or reordered sample")
    for key, row in records.items():
        for field in ("sha", "native"):
            require(set(row[field]) == set(ARMS) and all(len(bytes.fromhex(h)) == 32 for h in row[field].values()),
                    "Missing or malformed output hashes")
        counts = np.asarray(row["counts"])
        require(counts.shape == (5, 32) and counts.dtype.kind in "iu" and 0 <= counts.min()
                and counts.max() <= 5120 and set(row["columns"]) == set(POLICIES), "Invalid coverage")
        for arm in POLICIES:
            cols = api.demand.select(key, arm, counts)
            require(cols.tolist() == row["columns"][arm] and api.demand.write_mask(cols).sum() == 40 * 5120,
                    "Acquisition drift: " + key)


def verify():
    spec, lock = protocol(), read(LOCK)
    require(read(SPEC) == spec and lock["protocol"] == digest(SPEC), "Protocol changed")
    audit(spec["inputs"], lock["records"])
    require(lock["samples"][-1]["completed"] == len(GROUPS) * len(spec["inputs"]), "Missing group outputs")
    print("PASS PalmCity prediction lock", len(spec["inputs"]), "images", len(ARMS), "arms")


def sample(start):
    line = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                    "--format=csv,noheader,nounits"], text=True)
    gpu, mib = map(int, line.split(","))
    return dict(seconds=round(time.monotonic() - start, 2), gpu_percent=gpu, used_mib=mib,
                completed=sum(1 for _ in OUT.glob("*/*.npz")))


def run(workers, smoke=False):
    spec = protocol()
    require(not compute_pids(), "GPU occupied")
    if smoke:
        row = read(intake.REPORT)["train_records"][0]
        require(row["key"] == read(intake.DESIGN)["train"][0] and row["key"] not in spec["inputs"],
                "Training smoke split")
        inputs, workers = {row["key"]: row["rgb"]}, [1, 1, 1]
    else:
        require(not OUT.exists() and not LOCK.exists(), "Existing run")
        require(len(workers) == 3 and min(workers) >= 1 and sum(workers) <= 16, "Worker count")
        if not SPEC.exists():
            base.write(SPEC, spec)
        require(read(SPEC) == spec, "Protocol drift")
        print("FROZEN", digest(SPEC), "groups", workers, flush=True)
        inputs = spec["inputs"]
    rows = list(inputs.items())
    records = {key: dict(sha={}, native={}) for key in inputs}
    jobs = []
    for group, count in zip(GROUPS, workers, strict=True):
        if not smoke:
            (OUT / group).mkdir(parents=True, exist_ok=False)
        jobs.extend((group, rows[i::count]) for i in range(count))
    start = time.monotonic()
    samples = []
    with ProcessPoolExecutor(sum(workers)) as pool:
        pending = {pool.submit(worker, group, tasks, smoke) for group, tasks in jobs}
        while pending:
            done, pending = wait(pending, timeout=5)
            if not smoke:
                samples.append(sample(start))
                print("GPU", *samples[-1].values(), flush=True)
            for future in done:
                for key, (hashes, projected, diag) in future.result().items():
                    row = records[key]
                    require(not row["sha"].keys() & hashes.keys(), "Duplicate prediction")
                    row["sha"].update(hashes)
                    row["native"].update(projected)
                    row.update(diag)
    elapsed = round(time.monotonic() - start, 3)
    audit(inputs, records)
    if smoke:
        print("PASS training RGB only", list(inputs), len(ARMS), "arms", elapsed, "s")
        return
    require(protocol() == read(SPEC) == spec, "Protocol changed while predicting")
    base.write(LOCK, dict(protocol=digest(SPEC), records=records, workers=workers, samples=samples,
                          completed_unit="image-group archive", elapsed_s=elapsed))
    verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check", "smoke", "predict", "verify"])
    parser.add_argument("--workers", type=int, nargs=3, default=[5, 5, 6], metavar=("D12", "D18", "S12"))
    args = parser.parse_args()
    if args.stage == "check":
        print("PASS PalmCity protocol", len(protocol()["inputs"]), "images")
    elif args.stage == "verify":
        verify()
    else:
        run(args.workers, smoke=args.stage == "smoke")
