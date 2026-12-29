"""Selective propagation of R45's 40 observed views, with a horizontal stability certificate."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image

import round45_demand as demand
from round45_demand import (ROOT, Outdoor, corrected, cost, digest, fingerprint, read, require, save)

PUBLIC = ROOT / "results/round46/i1_propagation"
OUT = ROOT / "runs/round46/i1_propagation"
DESIGN = PUBLIC / "design.json"
EXPECTED = "23f28c4fe42d90be6a28eae876b1708db9fed3cb494d48adddd4299229965f39"
SPEC = PUBLIC / "protocol.json"
LOCK = PUBLIC / "predictions.json"
ARMS = read(DESIGN)["arms"]
INDEX = {name: index for index, name in enumerate(ARMS)}


def inputs():
    require(digest(DESIGN) == EXPECTED and len(INDEX) == 8, "Changed R46 design")
    upstream, tasks = demand.inputs()
    references = demand.verify(upstream)
    spec = dict(design=EXPECTED, code=digest(Path(__file__)), reference=digest(demand.LOCK),
                sources=digest(demand.SPEC), inputs=upstream["inputs"], arms=ARMS,
                checkpoint=upstream["checkpoint"], clip=upstream["clip"], heads=upstream["heads"],
                visual_calls=12 * len(tasks), requested_views=40 * len(tasks), full="R45 locked reference only")
    return spec, [(row, fit, references[row["key"]]) for row, fit in tasks]


def encode(torch, text, rgb, columns):
    crops = demand.crops(torch, rgb, columns)
    batch = crops.flatten(0, 1).permute(0, 3, 1, 2).float().div_(255)
    require(batch.shape == (40, 3, 128, 128), "CLIP request budget")
    views = torch.nn.functional.interpolate((batch - text.mean) / text.std, size=(224, 224),
                                            mode="bicubic", align_corners=False, antialias=True)
    sims = (text.net.encode_image(views, normalize=True) @ text.words.T).cpu().numpy().reshape(5, 8, 11)
    grid = demand.interpolate(sims, columns)
    anchors = grid[np.arange(5)[:, None], columns]
    padded = np.pad(grid, ((0, 0), (1, 1), (0, 0)), mode="wrap")
    tensor = torch.from_numpy(padded).cuda().permute(2, 0, 1).unsqueeze(0)
    up = torch.nn.functional.interpolate(tensor, size=(400, 2176), mode="bilinear", align_corners=False)
    return up[0, :, :, 64:-64].permute(1, 2, 0).contiguous(), np.pad(anchors, ((0, 0), (0, 0), (0, 2)))


def endpoints(columns):
    position = (np.arange(2048) + .5) / 64 - .5
    right = np.stack([np.searchsorted(row, position, side="right") % 8 for row in columns])
    left = (right - 1) % 8
    band = np.arange(5)[:, None]
    left_distance = (position - columns[band, left]) % 32
    right_distance = (columns[band, right] - position) % 32
    fraction = left_distance / (left_distance + right_distance)
    return left, right, fraction, np.minimum(left_distance, right_distance)


def certificate(torch, logits, word, anchors, columns, pixels, src, dst, fit, audit):
    rows, cols = np.divmod(pixels, 2048)
    vertical = ((rows + .5) / 80 - .5).clip(0, 4)
    top = vertical.astype(np.int64)
    dy = vertical - top
    left, right, fraction, nearest = endpoints(columns)
    positions = torch.from_numpy(pixels).to(logits.device)
    semantic = logits.view(-1, 13).index_select(0, positions).cpu().numpy() * fit["beta"]
    seq = np.arange(len(pixels))
    lower = semantic[seq, dst, None] - semantic
    distance = np.zeros(len(pixels))
    if audit:
        corners = []
        reconstructed = np.zeros_like(semantic)
    for band, weight in ((top, 1 - dy), (np.minimum(top + 1, 4), dy)):
        first = anchors[band, left[band, cols]]
        second = anchors[band, right[band, cols]]
        contrast = np.minimum(first[seq, dst, None] - first, second[seq, dst, None] - second)
        lower += fit["alpha"] * weight[:, None] * contrast
        distance += weight * nearest[band, cols]
        if audit:
            mix = fraction[band, cols, None]
            reconstructed += weight[:, None] * (first + mix * (second - first))
            corners.append((first * weight[:, None], second * weight[:, None]))
    lower[seq, dst] = np.inf
    robust = lower.min(1) > 0
    if not audit:
        return robust
    donor = lower[seq, src] > 0
    require(not np.any(robust & ~donor), "Robust selection not nested")
    actual = word.view(-1, 11).index_select(0, positions).cpu().numpy()
    np.testing.assert_allclose(reconstructed[:, :11], actual, rtol=0, atol=1e-11)
    exact = np.full_like(lower, np.inf)
    for upper in corners[0]:
        for bottom in corners[1]:
            scores = semantic + fit["alpha"] * (upper + bottom)
            exact = np.minimum(exact, scores[seq, dst, None] - scores)
    exact[seq, dst] = np.inf
    np.testing.assert_allclose(exact, lower, atol=1e-11, rtol=0)
    require(np.array_equal(robust, exact.min(1) > 0), "Corner disagreement")
    combined = semantic.copy()
    combined[:, :11] += fit["alpha"] * actual
    best = combined[seq, dst]
    combined[seq, dst] = -np.inf
    margin = best - combined.max(1)
    require(np.all(margin >= -1e-12), "Not the nominal winner")
    return robust, donor, margin, distance


def match(pixels, pair, quota, cost_vector):
    order = np.lexsort((pixels, cost_vector, pair))
    starts = np.cumsum(np.bincount(pair, minlength=169))
    first = np.r_[0, starts[:-1]]
    chosen = np.zeros(len(pixels), bool)
    chosen[order] = np.arange(len(pixels)) - first[pair[order]] < quota[pair[order]]
    require(np.array_equal(np.bincount(pair[chosen], minlength=169), quota), "Directed quota mismatch")
    return chosen


def infer(model, text, rgb, key, fit, audit=False):
    torch = model.t
    logits = cost.quantize(cost.visual_scores(model, rgb, "011"))
    counts = demand.cell_counts(demand.possible(torch, logits, fit))
    columns = demand.select(key, "active", counts)
    inside = demand.write_mask(columns)
    word, anchors = encode(torch, text, rgb, columns)
    raw, spread = corrected(logits, word, fit)
    active = np.where(inside, spread, raw)
    pixels = np.flatnonzero((raw != spread) & ~inside)
    src, dst = raw.ravel()[pixels].astype(int), spread.ravel()[pixels].astype(int)
    decisions = certificate(torch, logits, word, anchors, columns, pixels, src, dst, fit, audit)

    def apply(chosen):
        result = active.copy()
        result.ravel()[pixels[chosen]] = dst[chosen]
        return result

    if not audit:
        return apply(decisions)
    robust, donor, margin, distance = decisions
    pair = 13 * src + dst
    quota = np.bincount(pair[robust], minlength=169)
    masks = dict(raw=raw, active=active, active_spread=spread, robust=apply(robust), donor_only=apply(donor),
                 margin_matched=apply(match(pixels, pair, quota, -margin)),
                 near_matched=apply(match(pixels, pair, quota, distance)))
    return masks, columns, dict(proposals=len(pixels), robust=int(robust.sum()), donor_only=int(donor.sum()))


def predict(model, text, task, smoke):
    row, fit, reference = task
    key, path = row["key"], Path(row["path"])
    require(digest(path) == row["rgb"] and key in fit["evaluation"] and key not in fit["train"], "Input mismatch")
    with Image.open(path) as image:
        rgb = np.array(image.convert("RGB"))
    masks, columns, stats = infer(model, text, rgb, key, fit, audit=True)
    require(columns.tolist() == reference["columns"]["active"], "Different acquisition: " + key)
    with np.load(demand.OUT / (key + ".npz"), allow_pickle=False) as archive:
        masks["full"] = archive["pred"][demand.ARMS.index("full")]
    hashes = {name: fingerprint(masks[name]) for name in ARMS}
    for name in ARMS[:4]:
        require(hashes[name] == reference["sha"][demand.ARMS.index(name)], "R45 drift: " + name + " " + key)
    if smoke:
        require(fingerprint(infer(model, text, rgb, key, fit)) == hashes["robust"], "Online decision mismatch")
        print(key, stats, flush=True)
    else:
        with (OUT / (key + ".npz")).open("xb") as stream:
            np.savez_compressed(stream, pred=np.stack([masks[name] for name in ARMS]))
    return dict(sha=hashes, **stats)


def worker(job):
    rank, tasks, smoke = job
    model = Outdoor("s12")
    records, readings = {}, []
    with model.t.no_grad():
        text = cost.OnlineText(model.t)
        for step, task in enumerate(tasks, 1):
            records[task[0]["key"]] = predict(model, text, task, smoke)
            if not smoke and rank in (0, 1) and (step == 2 or step % 4 == 0):
                line = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used",
                                                "--format=csv,noheader,nounits"], text=True)
                readings.append(list(map(int, line.split(","))))
                print("GPU %, MiB", readings[-1], flush=True)
    return records, readings


def verify(spec):
    lock = read(LOCK)
    require(read(SPEC) == spec and lock["protocol"] == digest(SPEC)
            and list(lock["records"]) == [row["key"] for row in spec["inputs"]], "Protocol mismatch")
    previous = read(demand.LOCK)["records"]
    for key, record in lock["records"].items():
        require(list(record["sha"]) == ARMS and 0 <= record["robust"] <= record["donor_only"] <= record["proposals"],
                "Invalid nested decisions")
        require(all(record["sha"][name] == previous[key]["sha"][demand.ARMS.index(name)] for name in ARMS[:4]),
                "Anchor mismatch")
    return lock["records"]


def run(stage, workers):
    spec, tasks = inputs()
    if stage == "verify":
        print("PASS R46 paired anchors", len(verify(spec)))
        return
    smoke = stage == "smoke"
    if smoke:
        tasks = [next(task for task in tasks if task[0]["part"] == part) for part in demand.parent.PLAN["cohorts"]]
        workers = len(tasks)
    else:
        require(not LOCK.exists() and not SPEC.exists() and not OUT.exists() and 1 <= workers <= 16, "Existing output or worker count")
        OUT.mkdir(parents=True)
        save(SPEC, spec)
    records, samples = {}, []
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as executor:
        for future in as_completed([executor.submit(worker, (rank, tasks[rank::workers], smoke)) for rank in range(workers)]):
            batch, readings = future.result()
            records.update(batch)
            samples.extend(readings)
            print("images", len(records), flush=True)
    elapsed = time.monotonic() - start
    ordered = {row["key"]: records[row["key"]] for row, _, _ in tasks}
    if not smoke:
        save(LOCK, dict(protocol=digest(SPEC), workers=workers, elapsed_s=elapsed, samples=samples, records=ordered))
        verify(spec)
    print("PASS", stage, len(ordered), "images", len(ARMS), "arms", round(elapsed, 2), "s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "freeze", "verify"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    run(args.stage, args.workers)