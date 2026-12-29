"""Five-fold DensePASS predictions and separate all-source fits for SynPASS."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import time

import numpy as np

import round36_residual as residual
from round10_risk import folds
from round16_labels import verify as verify_reference
from round36_residual import ARMS, ROOT, compare, digest, fuse, prior, read, require, save
from round36_residual_score import assess

PUBLIC = ROOT / "results/round37/i1_oof"
MASKS = ROOT / "runs/round37/i1_oof"
DESIGN = "8c1eb136f2cbadce6952fdf8bb3a48649eddbaa792d0e0cc209ee2979120994e"
FIT = PUBLIC / "samples.npz"
MODEL = PUBLIC / "heads.json"
LOCK = PUBLIC / "predictions.json"
COUNTS = PUBLIC / "paired.npz"
REPORT = PUBLIC / "metrics.json"


def inputs():
    require(digest(PUBLIC / "design.json") == DESIGN and read(PUBLIC / "design.json")["arms"] == ARMS,
            "Changed R37 design")
    _, items, scores, meta, hashes = prior.inputs()
    ids = np.asarray(meta["ids"])
    dense = np.asarray(meta["part"]) == "dense"
    head = np.full(len(ids), 5, int)
    head[dense] = folds(ids[dense].tolist())
    require(np.bincount(head).tolist() == [20] * 5 + [166] and len(set(ids)) == 266, "Changed split")
    return items, scores, meta, hashes, ids, head


def samples(items, hashes, ids, head, workers):
    dense = head < 5
    require(not FIT.exists() and not MODEL.exists(), "Existing source data")
    tasks = [(item, hashes[item[0]]) for item, use in zip(items, dense) if use]
    with ProcessPoolExecutor(workers) as pool:
        values, labels = (np.stack(rows) for rows in zip(*pool.map(prior.sample, tasks)))
    with FIT.open("xb") as stream:
        np.savez_compressed(stream, ids=ids[dense], values=values, labels=labels, folds=head[dense])


def training_data(scores, ids, head):
    dense = head < 5
    with np.load(FIT, allow_pickle=False) as archive:
        values, labels = archive["values"], archive["labels"]
        require(np.array_equal(archive["ids"], ids[dense]) and np.array_equal(archive["folds"], head[dense])
                and values.shape == (100, 3200, 13) and labels.shape == values.shape[:2]
                and np.all((values == 0).sum(-1) == 1) and np.all((labels < 13) | (labels == 255)), "Source layout")
    with np.load(prior.FIT, allow_pickle=False) as previous:
        subset = head[dense] < 3
        require(np.array_equal(previous["ids"], ids[dense][subset])
                and np.array_equal(previous["values"], values[subset])
                and np.array_equal(previous["labels"], labels[subset]), "R35 sample mismatch")
    words = np.stack([prior.signal(grid, "joint", *prior.positions(key))
                      for key, grid in zip(ids[dense], scores[dense], strict=True)])
    return values, labels, words


def heads(scores, ids, head, workers):
    dense = head < 5
    values, labels, words = training_data(scores, ids, head)
    def fit_one(index):
        fit = head[dense] != index
        keys = ids[dense][fit].tolist()
        require(len(keys) == (100 if index == 5 else 80) and not set(keys).intersection(ids[head == index]),
                "Training/evaluation overlap")
        valid = fit[:, None] & (labels != 255)
        logits = values[valid].astype(float) / 2048
        target = labels[valid]
        beta = prior.inverse_temp(logits, target)
        alpha = prior.multiplier(beta * logits, target, words[valid])
        require(0 < beta <= 4 and 0 <= alpha <= 4, "Coefficient limits")
        return dict(train=keys, evaluation=ids[head == index].tolist(), samples=len(target), beta=beta, alpha=alpha)
    with ThreadPoolExecutor(min(workers, 6)) as pool:
        results = list(pool.map(fit_one, range(6)))
    return dict(design=DESIGN, code=digest(Path(__file__)), source=digest(FIT), posterior=digest(prior.LOCK),
                grid=digest(prior.GRID / "grid.npz"), calibration=digest(Path(prior.__file__)),
                fusion=digest(Path(residual.__file__)), heads=results)


def upsample(grid, key):
    import torch
    from torch.nn import functional
    padded = np.pad(grid, ((0, 0), (1, 1), (0, 0)), mode="wrap")
    tensor = torch.from_numpy(padded).cuda().permute(2, 0, 1).unsqueeze(0)
    up = functional.interpolate(tensor, size=(400, 2176), mode="bilinear", align_corners=False)
    word = up[0, :, :, 64:-64].permute(1, 2, 0).contiguous()
    rows, cols = prior.positions(key)
    np.testing.assert_allclose(word[rows, cols].cpu().numpy(), prior.interpolate(grid, rows, cols), atol=1e-10, rtol=0)
    return word


def worker(tasks):
    import torch
    records = {}
    with torch.inference_mode():
        for key, expected, ref, grid, index, model in tasks:
            require(key in model["evaluation"] and key not in model["train"], "Head mismatch")
            logits = torch.from_numpy(prior.posterior(key, expected)).cuda().double().div_(2048)
            word = upsample(grid, key)
            params = model["beta"], model["alpha"]
            masks = [logits.argmax(2).byte(), fuse(logits, word, *params), fuse(logits, word, *params, top_two=True),
                     fuse(logits, word.roll(1024, 1), *params)]
            masks.extend(fuse(logits, word.roll(-shift, 2), *params) for shift in range(1, 11))
            pred = torch.stack(masks).cpu().numpy()
            require(sha256(pred[0].tobytes()).hexdigest() == ref, "Raw winner mismatch")
            with (MASKS / (key + ".npz")).open("xb") as stream:
                np.savez_compressed(stream, pred=pred)
            records[key] = dict(head=int(index), sha=sha256(pred.tobytes()).hexdigest())
    return records


def predict(items, scores, hashes, head, models, workers):
    require(not LOCK.exists(), "Predictions already frozen")
    tasks = [(item[0], hashes[item[0]], item[1][0], grid, index, models["heads"][index])
             for item, grid, index in zip(items, scores, head, strict=True)]
    MASKS.mkdir(exist_ok=False, parents=True)
    start = time.monotonic()
    records = {}
    with ProcessPoolExecutor(workers) as pool:
        for block in pool.map(worker, [tasks[rank::workers] for rank in range(workers)]):
            records.update(block)
    require(len(records) == len(tasks), "Missing predictions")
    save(LOCK, dict(model=digest(MODEL), records=records, workers=workers, elapsed_s=time.monotonic() - start))
    print("PASS R37 frozen", len(records), "images,", len(ARMS), "arms")


def collect(job):
    path, item, expected, arms = job
    with np.load(path, allow_pickle=False) as archive:
        pred = archive["pred"]
    require(pred.shape == (arms, 400, 2048) and pred.dtype == np.uint8 and pred.max() < 13
            and sha256(pred.tobytes()).hexdigest() == expected
            and sha256(pred[0].tobytes()).hexdigest() == item[1][0], "Changed prediction: " + item[0])
    gt = prior.truth(item)
    valid = gt != 255
    truth = gt[valid].astype(np.int32)
    rows = np.arange(len(gt)) * 400 // len(gt)
    before = pred[0, rows][valid]
    hist, changes = [], []
    for mask in pred:
        after = mask[rows][valid]
        changed = before != after
        hist.append(np.bincount(truth * 13 + after, minlength=169).reshape(13, 13))
        changes.append([(pred[0] != mask).sum(), changed.sum(),
                        (changed & (after == truth)).sum(), (changed & (before == truth)).sum()])
    return np.stack(hist), np.asarray(changes), np.bincount(pred[0].ravel(), minlength=13)


def ledger(create, items, meta, ids, head, workers, folder=PUBLIC, masks=MASKS, arms=ARMS):
    path = folder / "paired.npz"
    lock = folder / "predictions.json"
    frozen = read(lock)
    require(frozen["model"] == digest(folder / "heads.json") and set(frozen["records"]) == set(ids)
            and all(frozen["records"][key]["head"] == index for key, index in zip(ids, head)), "Unpaired folds")
    if create:
        require(not path.exists() and not (folder / "metrics.json").exists(), "Existing scores")
        tasks = [(masks / (item[0] + ".npz"), item, frozen["records"][item[0]]["sha"], len(arms)) for item in items]
        with ProcessPoolExecutor(workers) as pool:
            hist, changes, area = (np.stack(values) for values in zip(*pool.map(collect, tasks)))
        with path.open("xb") as stream:
            np.savez_compressed(stream, ids=ids, head=head, hist=hist, changes=changes, area=area,
                                arms=arms, lock=digest(lock))
    with np.load(path, allow_pickle=False) as archive:
        require(archive["lock"].item() == digest(lock) and archive["arms"].tolist() == arms and
                np.array_equal(archive["ids"], ids) and np.array_equal(archive["head"], head), "Ledger order")
        hist, changes, area = archive["hist"], archive["changes"], archive["area"]
    with np.load(prior.REFERENCE / "paired.npz", allow_pickle=False) as archive:
        original = dict(archive)
    verify_reference(original, meta)
    correct = hist.trace(axis1=2, axis2=3)
    require(np.array_equal(hist[:, 0], original["hist"][:, 0]) and hist.min() >= 0
            and np.all(hist.sum(3) == hist[:, :1].sum(3)) and np.all(area.sum(1) == 400 * 2048)
            and changes.min() >= 0 and np.all(changes[:, :, 2:].sum(2) <= changes[:, :, 1])
            and np.array_equal(correct - correct[:, :1], changes[:, :, 2] - changes[:, :, 3]),
            "Different baseline, class support or pixel edits")
    return hist, changes, area


def points(hist, head, arms=ARMS):
    records = []
    for index in range(5):
        matrix = hist[head == index].sum(0)
        tp = matrix.diagonal(axis1=1, axis2=2)
        scores = (100 * tp / (matrix.sum(1) + matrix.sum(2) - tp).clip(1)).mean(1)
        records.append(dict(zip(arms, scores.tolist())))
    return records


def run(stage, workers):
    require(1 <= workers <= 12, "Worker count")
    items, scores, meta, hashes, ids, head = inputs()
    if stage == "fit":
        samples(items, hashes, ids, head, workers)
    models = heads(scores, ids, head, workers)
    if stage == "fit":
        save(MODEL, models)
        for index, row in enumerate(models["heads"]):
            print(index, len(row["train"]), len(row["evaluation"]), row["samples"], row["beta"], row["alpha"])
        return
    require(compare(models, read(MODEL)), "Source fits changed")
    if stage == "predict":
        predict(items, scores, hashes, head, models, workers)
        return
    hist, changes, area = ledger(stage == "score", items, meta, ids, head, workers)
    groups = {}
    for part in ("dense", "syn", "replica"):
        subset = np.asarray(meta["part"]) == part
        stats = assess(ids[subset], hist[subset], changes[subset], area[subset])
        groups[part] = stats
        for name in ("raw", "joint", "top2", "half_turn", "shift_median"):
            print(part, name, {field: round(stats["arms"][name][field][0], 5)
                  for field in ("miou", "accuracy", "recall", "alarms", "net", "recovered")})
        print("joint minus", {key: np.round(values["miou"], 5).tolist() for key, values in stats["joint_minus"].items()})
    checks = groups["dense"]["joint_minus"]
    passed = all(checks[key]["miou"][1] > 0 for key in ("raw", "half_turn", "shift_median"))
    result = dict(groups=groups, folds=points(hist, head), screen=passed, counts=digest(COUNTS),
                  reference=digest(prior.REFERENCE / "paired.npz"), seed=1234, draws=10000)
    if stage == "score":
        save(REPORT, result)
    else:
        require(compare(result, read(REPORT)), "R37 verification failed")
    print("PASS", stage, "mIoU screen", passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "predict", "score", "verify"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.stage, args.workers)