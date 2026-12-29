"""R39: replay the frozen DensePASS head on other frames from the same SynPASS sites."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
import time

import numpy as np

import round28_grid_extract as clip
import round37_oof as oof
import round38_guard as guarded
from round7_syn import canonical
from round16_visual import CHECKPOINT, Outdoor, ROOT, digest, read, require, save, trace
from round36_residual import ARMS, fuse

PUBLIC = ROOT / "results/round39/i1_frames"
OUT = ROOT / "runs/round39/i1_frames"
DESIGN = "2e7130523d10e2d5cbac67cfc32677f71e688471edbcf1016f8c023a676af386"
INDEX = ROOT / "configs/piers/paper20261109/datasets/synpass_samples.json"
PLAN = PUBLIC / "protocol.json"
GRID = PUBLIC / "grid.npz"
MASKS = OUT / "predictions"
LOCK = PUBLIC / "predictions.json"


def select():
    require(digest(PUBLIC / "design.json") == DESIGN and read(guarded.MODEL) == guarded.model(), "Changed design")
    old = [row for row in read(oof.prior.REFERENCE / "protocol.json")["rows"] if row["part"] != "dense"]
    samples = read(INDEX)["samples"]
    lookup = {row["image_id"]: row for row in samples}
    old_ids = {row["key"] for row in old}
    excluded = {lookup[key]["canonical_pixel_sha256"] for key in old_ids}
    groups = defaultdict(list)
    for sample in samples:
        path = Path(sample["source"]["path"])
        require(sample["source"]["root"] == "data" and path.parts[:2] == ("SynPASS", "img")
                and ".." not in path.parts, "Unexpected source path")
        if sample["image_id"] not in old_ids and sample["canonical_pixel_sha256"] not in excluded:
            groups[path.parent.name].append((path, sample))
    rows = []
    for original in old:
        before = Path(lookup[original["key"]]["source"]["path"])
        require(before.parent.name == original["group"], "Location mismatch")
        def priority(pair):
            path, sample = pair
            return (path.parts[2] == before.parts[2], -abs(int(path.stem)-int(before.stem)), sample["image_id"])
        path, frame = min(groups[original["group"]], key=priority)
        rows.append(dict(image_id=frame["image_id"], part=original["part"], route=original["group"],
            previous=original["key"], weather=path.parts[2], weather_changed=path.parts[2] != before.parts[2],
            source=str(path), source_sha256=frame["source_sha256"], pixels=frame["canonical_pixel_sha256"],
            input_sha256=frame["historical_canonical_png_sha256"]))
    require(len(rows) == 166 and all(len({row[key] for row in rows}) == 166 for key in ("image_id", "pixels", "route"))
            and [row["part"] for row in rows] == ["syn"]*80 + ["replica"]*86, "Duplicate or missing site")
    return rows


def specification():
    return dict(design=DESIGN, code=digest(Path(__file__)), items=select(), checkpoint=CHECKPOINT,
                source=digest(oof.MODEL), guard=digest(guarded.MODEL), index=digest(INDEX), arms=ARMS,
                clip=clip.WEIGHTS, extractor=digest(Path(clip.__file__)))


def prepare(workers):
    spec = specification()
    require(not PLAN.exists(), "Existing R39 protocol")
    folder = OUT / "images"
    folder.mkdir(parents=True, exist_ok=False)
    save(PLAN, spec)
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(canonical, [(row, folder) for row in spec["items"]]))
    save(PUBLIC / "rgb.json", dict(protocol=digest(PLAN), rgb=[row["input_sha256"] for row in rows]))
    print("PASS", len(rows), "distinct replacement images; changed weather", sum(r["weather_changed"] for r in rows))


def inputs():
    spec = read(PLAN)
    lock = read(PUBLIC / "rgb.json")
    require(spec == specification() and lock["protocol"] == digest(PLAN), "R39 cohort changed")
    head = read(oof.MODEL)["heads"][5]
    require(len(head["train"]) == 100 and set(head["evaluation"]) == {row["previous"] for row in spec["items"]}
            and not set(head["train"]) & {row["image_id"] for row in spec["items"]}, "Not the all-source head")
    rows = [(row["image_id"], OUT / "images" / (row["image_id"] + ".png"), rgb)
            for row, rgb in zip(spec["items"], lock["rgb"], strict=True)]
    return rows, head


def extract(workers):
    rows, _ = inputs()
    weight = ROOT.parent / "clip_cache/open_clip_pytorch_model.bin"
    require(digest(weight) == clip.WEIGHTS and not GRID.exists(), "CLIP weights or output mismatch")
    jobs = [(rows[rank::workers], weight, 3, rank == 0, False) for rank in range(workers)]
    scores = np.empty((len(rows), 5, 32, 11), np.float32)
    samples = []
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for rank, (values, readings, _) in enumerate(pool.map(clip.worker, jobs)):
            require(scores[rank::workers].shape == values.shape, "Incomplete grid shard")
            scores[rank::workers] = values
            samples.extend(readings)
    clip.nominate(scores)
    with GRID.open("xb") as stream:
        np.savez_compressed(stream, sim=scores, ids=[row[0] for row in rows], prompts=clip.TEXT)
    save(PUBLIC / "grid.json", dict(grid=digest(GRID), rgb=digest(PUBLIC / "rgb.json"), workers=workers,
         elapsed_s=time.monotonic() - start, samples=samples))
    print("PASS", scores.shape, "contexts", len(scores)*160)


def posterior(model, path, smoke):
    torch = model.t
    patches = torch.empty((9, 13, 400, 512), device="cuda", dtype=torch.float32)
    calls = []
    def capture(module, args, output):
        frame = len(calls) % 9
        require(args[0] == frame and len(calls) < 18, "Unexpected frame order")
        prob = output[0][0].float().index_select(1, model.rows)[:, :, ::2].softmax(0)
        if len(calls) < 9:
            patches[frame].copy_(prob)
        else:
            patches[8-frame].add_(prob).mul_(.5)
        calls.append(frame)
    model.tokens = []
    hook = model.model.register_forward_hook(capture)
    try:
        post, hard, audit = model.engine.predict(path, project_on_device=True)
    finally:
        hook.remove()
    require(len(calls) == audit["forward_calls"] == 18 and model.tokens == trace("d18")
            and not audit["ground_truth_reads"] and not audit["weights_updated"]
            and not model.engine.audit["fallbacks"], "Wrong visual reference")
    sums = torch.zeros((13, 400, 2048), device="cuda")
    for frame, start in enumerate(range(0, 1537, 192)):
        sums[:, :, start:start+512].add_(patches[frame])
    largest, winner = sums.max(0, keepdim=True)
    require(np.array_equal(hard, winner[0].byte().cpu().numpy()) and bool(largest.min() > 0), "d18 hard mismatch")
    encoded = sums.div_(largest).clamp_min_(1e-10).log_().clamp_min_(-16).mul_(2048).round_().clamp_max_(-1).short()
    encoded.scatter_(0, winner, 0)
    logits = encoded.permute(1, 2, 0).contiguous().double().div_(2048)
    if smoke:
        require(np.max(abs(logits.softmax(2).cpu().numpy() - post.transpose(1, 2, 0))) < .001,
                "Different probability projection")
    return logits, hard


def worker(job):
    rows, head, smoke, monitor = job
    records, samples = {}, []
    model = oof.prior.cache.Outdoor("d18")
    params = head["beta"], head["alpha"]
    with model.t.no_grad():
        for index, (key, path, expected, grid) in enumerate(rows):
            require(digest(path) == expected, "Input changed: " + key)
            logits, hard = posterior(model, path, smoke)
            word = oof.upsample(grid, key)
            masks = [logits.argmax(2).byte(), fuse(logits, word, *params), fuse(logits, word, *params, top_two=True),
                     fuse(logits, word.roll(1024, 1), *params)]
            masks.extend(fuse(logits, word.roll(-shift, 2), *params) for shift in range(1, 11))
            raw = model.t.stack(masks).cpu().numpy()
            require(np.array_equal(raw[0], hard), "Raw winner drift")
            preds = np.concatenate([raw, guarded.guard(hard, raw)])
            if not smoke:
                with (MASKS / (key + ".npz")).open("xb") as stream:
                    np.savez_compressed(stream, pred=preds)
            records[key] = dict(base=sha256(hard.tobytes()).hexdigest(), sha=sha256(preds.tobytes()).hexdigest())
            if monitor and index % 2 == 0:
                info = subprocess.check_output(["nvidia-smi", "-i", "0", "--format=csv,noheader,nounits",
                                                "--query-gpu=utilization.gpu,memory.used"], text=True)
                util, used = map(int, info.strip().split(","))
                samples.append(dict(images=index+1, gpu_percent=util, device_mib=used))
                print("Shard", len(rows), samples[-1], flush=True)
    return records, samples


def predict(smoke, workers):
    rows, head = inputs()
    meta = read(PUBLIC / "grid.json")
    require(meta["grid"] == digest(GRID) and meta["rgb"] == digest(PUBLIC / "rgb.json"), "Grid drift")
    with np.load(GRID, allow_pickle=False) as archive:
        require(archive["ids"].tolist() == [row[0] for row in rows] and archive["prompts"].tolist() == clip.TEXT,
                "Wrong grid pairing")
        scores, _ = clip.nominate(archive["sim"])
    scores = (scores - scores.mean(2, keepdims=True)) / scores.std(2, keepdims=True).clip(.001)
    tasks = [(*row, grid) for row, grid in zip(rows, scores, strict=True)]
    if smoke:
        tasks = [tasks[0], tasks[80]]
    else:
        require(not LOCK.exists(), "Existing prediction archive")
        MASKS.mkdir(exist_ok=False)
    workers = min(workers, len(tasks))
    jobs = [(tasks[rank::workers], head, smoke, rank == 0) for rank in range(workers)]
    start = time.monotonic()
    records, samples = {}, []
    with ProcessPoolExecutor(workers) as pool:
        for block, readings in pool.map(worker, jobs):
            records.update(block)
            samples.extend(readings)
    elapsed = time.monotonic() - start
    require(len(records) == len(tasks), "Missing images")
    if not smoke:
        save(LOCK, dict(protocol=digest(PLAN), grid=digest(PUBLIC / "grid.json"), records=records,
             workers=workers, calls=len(tasks)*18, elapsed_s=elapsed, samples=samples))
    print("PASS", len(records), "paired images", len(tasks)*18, "d18 calls", round(elapsed, 2), "seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "grid", "smoke", "predict"])
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    require(1 <= args.workers <= 16, "Worker count")
    if args.stage == "prepare":
        prepare(args.workers)
    elif args.stage == "grid":
        extract(min(args.workers, 4))
    else:
        predict(args.stage == "smoke", args.workers)