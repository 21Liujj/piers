"""R29 independent region proposals and cross-scale semantic verification, without GT."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image

from round16_visual import CHECKPOINT, OUT as CACHE, Outdoor, ROOT, digest, manifest, read, require, save
from round28_grid_extract import NAMES, PUBLIC as GRID, TEXT, load_rgb, nominate

PUBLIC = ROOT / "results/round29/i1_proposals"
OUT = ROOT / "runs/round29/i1_proposals"
REFERENCE = ROOT / "results/round16/visual"
DESIGN = "a0ad132f28d683e115e9cf7466ff3a1cfcf40d01df1adf8990cb11dfa26f318b"
QUERIES = np.array([5, 6, 7])
SHIFTS = ["shift_" + str(index) for index in range(1, 11)]
ARMS = ["unchanged", "semantic", "aligned", "half_turn", *SHIFTS, "all_regions"]
BANDS = [(0, 160, 0), (160, 240, 72), (240, 400, 144)]
REGIONS = np.repeat(np.arange(3), [160, 80, 160])[:, None] * 16 + np.arange(2048) // 128


def reference():
    plan = read(PUBLIC / "design.json")
    require(digest(PUBLIC / "design.json") == DESIGN and plan["arms"] == ARMS
            and plan["queries"] == QUERIES.tolist() and plan["names"] == [NAMES[key] for key in QUERIES],
            "Changed R29 design")
    ref = read(REFERENCE / "frozen.json")
    protocol = read(REFERENCE / "protocol.json")
    require(ref["protocol"] == digest(REFERENCE / "protocol.json") and protocol["arms"][0] == "d18"
            and protocol["checkpoint"] == CHECKPOINT and len(ref["records"]) == 266
            and [row["key"] for row in ref["records"]] == [row["key"] for row in protocol["rows"]],
            "Changed d18 cohort")
    return protocol["rows"], [row["sha"][0] for row in ref["records"]]


def original(key, expected):
    pred = np.load(CACHE / "d18" / (key + ".npy"), allow_pickle=False)
    require(pred.shape == (400, 2048) and pred.dtype == np.uint8 and pred.max() < 13
            and sha256(pred.tobytes()).hexdigest() == expected, "Wrong d18 mask " + key)
    return pred


def support(pred):
    return np.bincount((REGIONS * 13 + pred).ravel(), minlength=48 * 13).reshape(48, 13)[:, QUERIES]


def proposals(rows, areas):
    require(digest(GRID / "grid.npz") == read(GRID / "frozen.json")["grid"], "R28 grid drift")
    with np.load(GRID / "grid.npz", allow_pickle=False) as grid:
        require(grid["ids"].tolist() == [row["key"] for row in rows]
                and grid["rgb"].tolist() == [row["rgb"] for row in rows]
                and grid["prompts"].tolist() == TEXT, "Unpaired RGB or prompts")
        scores, picks = nominate(grid["sim"])
        require(np.array_equal(picks, grid["picks"]), "Changed RGB nominations")
    values = scores.reshape(len(rows), 5, 16, 2, 11).max(3)
    spatial = np.concatenate([values[:, :2].max(1), values[:, 2], values[:, 3:].max(1)], axis=1)
    def best(matrix):
        top = np.argsort(-matrix, axis=1, kind="stable")[:, :2]
        selected = np.zeros_like(matrix, bool)
        np.put_along_axis(selected, top, True, axis=1)
        return selected
    aligned = best(spatial[:, :, QUERIES])
    rotated = np.roll(aligned.reshape(-1, 3, 16, 3), 8, axis=2).reshape(aligned.shape)
    shifted = [best(spatial[:, :, (QUERIES + offset) % 11]) for offset in range(1, 11)]
    votes = np.stack([np.zeros_like(aligned), best(areas), aligned, rotated, *shifted,
                      np.ones_like(aligned)], axis=1)
    require(votes.shape == (266, len(ARMS), 48, 3) and np.all(votes[:, 1:-1].sum(2) == 2), "Budget")
    return votes


def prepare():
    rows, refs = reference()
    areas = np.stack([support(original(row["key"], expected)) for row, expected in zip(rows, refs)])
    votes = proposals(rows, areas)
    path = PUBLIC / "proposals.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream, ids=[row["key"] for row in rows], areas=areas, votes=votes, arms=ARMS)
    save(PUBLIC / "protocol.json", dict(design=DESIGN, code=digest(Path(__file__)),
         reference=digest(REFERENCE / "frozen.json"), grid=digest(GRID / "grid.npz"),
         checkpoint=CHECKPOINT, proposals=digest(path), backend=digest(Path(__file__).with_name("round16_visual.py"))))
    print("PASS frozen proposals", votes.shape, "distinct windows per image", votes.any(3).sum(2).mean(0))


def locked():
    rows, refs = reference()
    meta = read(PUBLIC / "protocol.json")
    path = PUBLIC / "proposals.npz"
    require(meta == dict(design=DESIGN, code=digest(Path(__file__)),
            reference=digest(REFERENCE / "frozen.json"), grid=digest(GRID / "grid.npz"),
            checkpoint=CHECKPOINT, proposals=digest(path), backend=digest(Path(__file__).with_name("round16_visual.py"))),
            "Changed proposal lock")
    with np.load(path, allow_pickle=False) as archive:
        areas, votes = archive["areas"], archive["votes"]
        require(archive["ids"].tolist() == [row["key"] for row in rows] and archive["arms"].tolist() == ARMS
                and np.array_equal(votes, proposals(rows, areas)), "Different requests")
    return rows, refs, areas, votes


def view(model, image, region):
    band, sector = divmod(region, 16)
    start, stop, top = BANDS[band]
    cols = (sector * 128 - 64 + np.arange(256)) % 2048
    crop = image[top:top + 256, cols]
    require(np.array_equal(crop[start-top:stop-top, 64:192], image[start:stop, sector*128:sector*128+128]),
            "Footprint misalignment")
    resized = np.array(Image.fromarray(crop).resize((1024, 1024), Image.Resampling.BICUBIC))
    tensor = model.t.from_numpy(resized).permute(2, 0, 1).contiguous().float().div_(255)
    tensor = ((tensor - model.engine.mean) / model.engine.std).cuda()
    model.bank._init_output_dict_source()
    logits = model.model(0, tensor.unsqueeze(0))[0][0]
    require(logits.shape == (13, 1024, 1024), "Invalid verifier grid")
    probs = logits[:, (start-top)*4:(stop-top)*4:4, 256:768:4].float().softmax(0)
    confidence, label = probs.max(0)
    packed = (label * 8 + (confidence * 8).long().clamp_max(7)).byte()
    model.bank._init_output_dict_source()
    return packed


def worker(task):
    rows, smoke, monitor = task
    model = Outdoor("d18")
    model.tokens = []
    records, samples = {}, []
    calls = 0
    with model.t.no_grad():
        for index, row in enumerate(rows):
            key = row["key"]
            image = load_rgb((key, Path(row["path"]), row["rgb"]))
            canvas = model.t.full((400, 2048), 255, dtype=model.t.uint8, device="cuda")
            for region in range(48):
                start, stop, _ = BANDS[region // 16]
                left = (region % 16) * 128
                canvas[start:stop, left:left+128] = view(model, image, region)
                calls += 1
            if smoke:
                require(model.t.equal(view(model, image, 0), canvas[:160, :128]), "Frame state leaked")
                calls += 1
            packed = canvas.cpu().numpy()
            require(packed.max() < 104 and not model.tokens and not model.engine.audit["fallbacks"],
                    "Uncovered output or unexpected history")
            records[key] = sha256(packed.tobytes()).hexdigest()
            if not smoke:
                with (OUT / (key + ".npy")).open("xb") as stream:
                    np.save(stream, packed, allow_pickle=False)
            if monitor and (index == 0 or index % 2 == 1):
                info = subprocess.check_output(["nvidia-smi", "-i", "0", "--format=csv,noheader,nounits",
                                               "--query-gpu=utilization.gpu,memory.used"], text=True)
                util, used = map(int, info.strip().split(","))
                samples.append(dict(images=index + 1, gpu_percent=util, device_mib=used))
                print("Shard", index + 1, "/", len(rows), samples[-1], flush=True)
    return records, calls, samples, model.t.cuda.max_memory_allocated() / 2**20


def infer(smoke, workers):
    rows = manifest(ROOT / "runs/round10")
    reference_rows = reference()[0] if smoke else locked()[0]
    require(all({key: row[key] for key in ref} == ref for row, ref in zip(rows, reference_rows, strict=True))
            and 1 <= workers <= 16, "Different source images or workers")
    if smoke:
        rows = [rows[index] for index in (0, 80, 180)]
    else:
        OUT.mkdir(parents=True, exist_ok=False)
    workers = min(workers, len(rows))
    start = time.monotonic()
    results, samples, peaks = {}, [], []
    calls = 0
    with ProcessPoolExecutor(workers) as pool:
        tasks = [pool.submit(worker, (rows[rank::workers], smoke, rank == 0)) for rank in range(workers)]
        for task in as_completed(tasks):
            records, count, readings, peak = task.result()
            results.update(records)
            samples.extend(readings)
            peaks.append(peak)
            calls += count
    elapsed = time.monotonic() - start
    require(set(results) == {row["key"] for row in rows} and calls == (48 + int(smoke)) * len(rows), "Missing views")
    if not smoke:
        save(PUBLIC / "frozen.json", dict(protocol=digest(PUBLIC / "protocol.json"), records=results,
             elapsed_s=elapsed, workers=workers, calls=calls, samples=samples, peak_worker_mib=max(peaks)))
    print("PASS", len(results), "images", calls, "calls", round(elapsed, 2), "seconds; peak worker MiB", max(peaks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "smoke", "infer"])
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        infer(args.stage == "smoke", args.workers)