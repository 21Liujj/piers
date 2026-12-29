"""Fit source-only residuals and freeze native-resolution dense predictions before scoring."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy.optimize import minimize
from scipy.special import softmax

import round35_posterior as cache
from round10_risk import folds
from round13_transfer_score import inverse_temp
from round16_labels import jobs
from round20_i1_wild import compare
from round28_grid_extract import PUBLIC as GRID, TEXT, nominate
from round35_posterior import (ARMS, DESIGN, LOCK, OUT, PUBLIC, REFERENCE, ROOT, digest,
                               read, reference, require, save)

FIT = PUBLIC / "fit.npz"
MODEL = PUBLIC / "model.json"
PRED = PUBLIC / "predictions.json"
MASKS = OUT / "predictions"
RIDGE = .002


def inputs():
    records = reference(ROOT / "results")
    lock = read(LOCK)
    items, meta = jobs(REFERENCE, ROOT.parent / "data")
    ids = np.asarray(meta["ids"])
    require(lock["code"] == digest(Path(cache.__file__)) and lock["design"] == DESIGN
            and lock["reference"] == digest(REFERENCE / "frozen.json") and set(lock["records"]) == set(ids)
            and lock["checkpoint"] == cache.CHECKPOINT and lock["calls"] == 18 * len(ids), "Wrong d18 lock")
    require(digest(GRID / "grid.npz") == read(GRID / "frozen.json")["grid"], "Changed R28 features")
    with np.load(GRID / "grid.npz", allow_pickle=False) as grid:
        require(np.array_equal(ids, grid["ids"]) and grid["rgb"].tolist() == [row[0]["rgb"] for row in records]
                and grid["prompts"].tolist() == TEXT, "Unpaired localization evidence")
        scores, _ = nominate(grid["sim"])
    scores = (scores - scores.mean(2, keepdims=True)) / scores.std(2, keepdims=True).clip(.001)
    dense = np.asarray(meta["part"]) == "dense"
    train = np.zeros(len(ids), bool)
    train[dense] = folds(ids[dense].tolist()) < 3
    require(train.sum() == 60 and ids[train].tolist() == read(ROOT / "results/round27/i1_local/decisions.json")["train_ids"],
            "Unrecognized fit subset")
    return train, items, scores, meta, lock["records"]


def posterior(key, expected):
    values = np.load(OUT / (key + ".npy"), allow_pickle=False)
    require(values.shape == (400, 2048, 13) and values.dtype == np.int16
            and sha256(values.tobytes()).hexdigest() == expected, "Posterior mismatch: " + key)
    return values


def truth(item):
    key, _, _, path, expected, height, mapping = item
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, "Annotation changed: " + key)
    with Image.open(BytesIO(raw)) as image:
        labels = np.asarray(image)
    require(labels.shape == (height, 2048) and labels.min() >= 0 and
            np.all((labels < len(mapping)) | (labels == 255)), "Invalid native label grid")
    lut = np.full(256, 255, np.uint8)
    lut[:len(mapping)] = mapping
    return lut[labels]


def positions(key):
    seed = int.from_bytes(sha256(key.encode()).digest()[:8], "little") + 1234
    rng = np.random.default_rng(seed)
    rows, cols = np.indices((25, 128)).reshape(2, -1)
    return 16 * rows + rng.integers(16, size=len(rows)), 16 * cols + rng.integers(16, size=len(cols))


def interpolate(grid, rows, cols):
    vertical = ((rows + .5) / 80 - .5).clip(0, 4)
    horizontal = ((cols + .5) / 64 - .5) % 32
    top = vertical.astype(int)
    left = horizontal.astype(int)
    right = (left + 1) % 32
    bottom = np.minimum(top + 1, 4)
    dx, dy = (horizontal - left)[:, None], (vertical - top)[:, None]
    return ((1 - dy) * ((1 - dx) * grid[top, left] + dx * grid[top, right])
            + dy * ((1 - dx) * grid[bottom, left] + dx * grid[bottom, right]))


def sample(task):
    item, expected = task
    values = posterior(item[0], expected)
    rows, cols = positions(item[0])
    return values[rows, cols], truth(item)[rows, cols]


def features(values):
    return np.column_stack([np.ones(len(values)), (values - values.mean(1, keepdims=True)) / 4])


def residual(values, labels, beta, bias_only):
    design = features(values)
    if bias_only:
        design = design[:, :1]
    baseline = beta * values
    index = np.arange(len(values))
    def objective(flat):
        coef = flat.reshape(-1, 13)
        logits = baseline + design @ coef
        logits -= logits.max(1, keepdims=True)
        prob = np.exp(logits)
        norm = prob.sum(1)
        loss = (np.log(norm) - logits[index, labels]).mean() + RIDGE * (flat @ flat) / 2
        prob /= norm[:, None]
        prob[index, labels] -= 1
        grad = design.T @ prob / len(index) + RIDGE * coef
        return loss, grad.ravel()
    solution = minimize(objective, np.zeros(13 * design.shape[1]), method="L-BFGS-B", jac=True,
                        options=dict(gtol=1e-8, ftol=1e-13, maxiter=400))
    require(solution.success and np.abs(solution.jac).max() < 1e-5, "Source optimizer failed")
    return solution.x.reshape(-1, 13)


def multiplier(baseline, labels, word):
    index = np.arange(len(labels))
    def slope(value):
        probs = softmax(baseline + value * word, axis=1)
        return ((probs * word).sum(1) - word[index, labels]).mean() + RIDGE * value
    lower, upper = 0., 4.
    if slope(lower) >= 0:
        return lower
    if slope(upper) <= 0:
        return upper
    for _ in range(28):
        middle = (lower + upper) / 2
        if slope(middle) > 0:
            upper = middle
        else:
            lower = middle
    return (lower + upper) / 2


def signal(grid, name, rows, cols):
    if name == "half_turn":
        grid = np.roll(grid, 16, axis=1)
    elif name.startswith("shift_"):
        grid = np.roll(grid, -int(name.split("_")[1]), axis=2)
    return np.pad(interpolate(grid, rows, cols), ((0, 0), (0, 2)))


def fit_model(train, items, scores, meta, hashes, create, workers):
    ids = np.asarray(meta["ids"])[train]
    tasks = [(items[index], hashes[items[index][0]]) for index in np.flatnonzero(train)]
    if create:
        require(not FIT.exists() and not MODEL.exists(), "Existing R35 fit")
        with ProcessPoolExecutor(workers) as pool:
            data, labels = (np.stack(values) for values in zip(*pool.map(sample, tasks)))
        with FIT.open("xb") as stream:
            np.savez_compressed(stream, ids=ids, values=data, labels=labels)
    with np.load(FIT, allow_pickle=False) as archive:
        require(np.array_equal(archive["ids"], ids), "Wrong sample order")
        data, labels = archive["values"], archive["labels"]
    require(data.shape == (60, 3200, 13) and labels.shape == (60, 3200)
            and np.all((data == 0).sum(2) == 1), "Wrong fit data")
    valid = labels < 13
    values = data[valid].astype(float) / 2048
    labels = labels[valid]
    require(np.bincount(labels, minlength=13).min() > 0, "Missing fit classes")
    beta = inverse_temp(values, labels)
    bias = residual(values, labels, beta, True)
    coef = residual(values, labels, beta, False)
    baseline = beta * values + features(values) @ coef
    def estimate(name):
        word = np.stack([signal(grid, name, *positions(key)) for key, grid in zip(ids, scores[train])])[valid]
        return multiplier(baseline, labels, word)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(min(6, workers)) as pool:
        scales = dict(zip(ARMS[3:], pool.map(estimate, ARMS[3:])))
    return dict(code=digest(Path(__file__)), fit=digest(FIT), posterior=digest(LOCK),
                grid=digest(GRID / "grid.npz"), count=len(labels), beta=beta, bias=bias.tolist(),
                semantic=coef.tolist(), scales=scales, arms=ARMS, ridge=RIDGE)


def predict(task):
    import torch
    from torch.nn import functional

    rows, model = task
    coef = torch.tensor(model["semantic"], device="cuda", dtype=torch.float64)
    bias = torch.tensor(model["bias"], device="cuda", dtype=torch.float64)
    results = {}
    with torch.inference_mode():
        for item, expected, grid in rows:
            key = item[0]
            values = torch.from_numpy(posterior(key, expected)).cuda().double().div_(2048)
            original = values.argmax(2).byte()
            require(sha256(original.cpu().numpy().tobytes()).hexdigest() == item[1][0], "Raw d18 changed")
            centered = (values - values.mean(2, keepdim=True)) / 4
            semantic = model["beta"] * values + (centered @ coef[1:]) + coef[0]
            primary = semantic.argmax(2).byte()
            masks = [original, (model["beta"] * values + bias).argmax(2).byte(), primary]
            padded = np.pad(grid, ((0, 0), (1, 1), (0, 0)), mode="wrap")
            tensor = torch.from_numpy(padded).cuda().permute(2, 0, 1).unsqueeze(0)
            word = functional.interpolate(tensor, size=(400, 2176), mode="bilinear", align_corners=False)
            word = word[0, :, :, 64:-64].permute(1, 2, 0).contiguous()
            yy, xx = positions(key)
            np.testing.assert_allclose(word[yy, xx].cpu().numpy(), interpolate(grid, yy, xx), atol=1e-10, rtol=0)
            for name in ARMS[3:]:
                scale = model["scales"][name]
                if scale == 0:
                    masks.append(primary)
                    continue
                text = word
                if name == "half_turn":
                    text = word.roll(1024, 1)
                elif name.startswith("shift_"):
                    text = word.roll(-int(name.split("_")[1]), 2)
                fused = semantic.clone()
                fused[:, :, :11].add_(text, alpha=scale)
                masks.append(fused.argmax(2).byte())
            result = torch.stack(masks).cpu().numpy()
            with (MASKS / (key + ".npz")).open("xb") as stream:
                np.savez_compressed(stream, pred=result)
            results[key] = sha256(result.tobytes()).hexdigest()
    return results


def run(stage, workers):
    require(1 <= workers <= 14, "Invalid workers")
    train, items, scores, meta, hashes = inputs()
    if stage in ("fit", "verify"):
        model = fit_model(train, items, scores, meta, hashes, stage == "fit", workers)
        if stage == "fit":
            save(MODEL, model)
        else:
            require(compare(model, read(MODEL)), "Different source fit")
        print("PASS", stage, model["count"], "valid samples; beta", model["beta"], "scales", model["scales"])
        return
    model = read(MODEL)
    require(model["code"] == digest(Path(__file__)) and model["fit"] == digest(FIT)
            and model["posterior"] == digest(LOCK) and model["grid"] == digest(GRID / "grid.npz"), "Fit changed")
    require(not PRED.exists(), "Existing R35 predictions")
    MASKS.mkdir(exist_ok=False)
    rows = [(items[index], hashes[items[index][0]], scores[index]) for index in np.flatnonzero(~train)]
    records = {}
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for block in pool.map(predict, [(rows[rank::workers], model) for rank in range(workers)]):
            records.update(block)
    require(len(records) == 206, "Missing predictions")
    save(PRED, dict(model=digest(MODEL), records=records, elapsed_s=time.monotonic() - start, workers=workers))
    print("PASS masks frozen", len(records), "images", len(ARMS), "arms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "predict", "verify"])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.stage, args.workers)