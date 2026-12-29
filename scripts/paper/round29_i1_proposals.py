"""Source-only acceptance calibration and paired native scoring for R29."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from round9_verify import interval, weights
from round10_risk import folds
from round16_labels import jobs, verify as verify_reference
from round20_i1_wild import compare
from round29_proposals import (ARMS, OUT, PUBLIC, QUERIES, REFERENCE, REGIONS, ROOT, SHIFTS,
                               digest, locked, original, read, require, save, support)

SHAPE = (13, 3, 8, 2)
GROUPS = int(np.prod(SHAPE))
LOCK = PUBLIC / "acceptance.json"
FIT = PUBLIC / "fit.npz"
TARGET = PUBLIC / "target.npz"
METRICS = PUBLIC / "metrics.json"


def inputs():
    rows, refs, areas, votes = locked()
    frozen = read(PUBLIC / "frozen.json")
    items, meta = jobs(REFERENCE, ROOT.parent / "data")
    ids = np.asarray(meta["ids"])
    parts = np.asarray(meta["part"])
    require(frozen["protocol"] == digest(PUBLIC / "protocol.json") and frozen["calls"] == 48 * len(ids)
            and set(ids) == set(frozen["records"]) and ids.tolist() == [row["key"] for row in rows]
            and refs == [item[1][0] for item in items], "Prediction provenance")
    train = np.zeros(len(ids), bool)
    train[parts == "dense"] = folds(ids[parts == "dense"].tolist()) < 3
    require(train.sum() == 60 and ids[train].tolist() == read(ROOT / "results/round27/i1_local/decisions.json")["train_ids"],
            "Source split drift")
    tasks = [(item, frozen["records"][item[0]], area) for item, area in zip(items, areas, strict=True)]
    return train, votes, areas, tasks, meta


def candidates(pred, packed, areas):
    local = packed // 8
    mask = (local >= 5) & (local <= 7) & (local != pred)
    region = REGIONS[mask]
    proposed = local[mask].astype(np.int64) - 5
    features = (pred[mask], proposed, packed[mask] % 8, (areas[region, proposed] > 0).astype(int))
    return mask, region * GROUPS + np.ravel_multi_index(features, SHAPE)


def collect(task):
    item, expected, areas = task
    key, refs, _, path, label_sha, height, mapping = item
    pred = original(key, refs[0])
    packed = np.load(OUT / (key + ".npy"), allow_pickle=False)
    require(sha256(packed.tobytes()).hexdigest() == expected and packed.shape == pred.shape
            and packed.max() < 104 and np.array_equal(support(pred), areas), "Verifier drift: " + key)
    mask, codes = candidates(pred, packed, areas)
    keys, inverse, raw = np.unique(codes, return_inverse=True, return_counts=True)
    groups = np.full(pred.shape, -1, np.int32)
    groups[mask] = inverse.reshape(-1)
    source = path.read_bytes()
    require(sha256(source).hexdigest() == label_sha, "GT drift: " + key)
    with Image.open(BytesIO(source)) as image:
        labels = np.asarray(image)
    require(labels.shape == (height, 2048) and labels.min() >= 0
            and np.all((labels < len(mapping)) | (labels == 255)), "Native grid labels")
    lut = np.full(256, 255, np.uint8)
    lut[:len(mapping)] = mapping
    gt = lut[labels]
    rows = np.arange(height) * 400 // height
    valid = gt != 255
    baseline = np.bincount(gt[valid].astype(int) * 13 + pred[rows][valid], minlength=169).reshape(13, 13)
    native = groups[rows]
    changed = native >= 0
    counts = np.bincount(native[changed] * 14 + np.minimum(gt[changed], 13),
                         minlength=14 * len(keys)).reshape(-1, 14)
    return baseline, keys, raw, counts


def ledger(path, tasks, subset, meta, workers, create):
    indices = np.flatnonzero(subset)
    ids = np.asarray(meta["ids"])[indices]
    if create:
        require(not path.exists(), "Existing counts")
        with ProcessPoolExecutor(workers) as pool:
            records = list(pool.map(collect, [tasks[index] for index in indices]))
        hist, keys, raw, counts = zip(*records)
        with path.open("xb") as stream:
            np.savez_compressed(stream, ids=ids, hist=np.stack(hist), keys=np.concatenate(keys),
                raw=np.concatenate(raw), counts=np.concatenate(counts), sizes=[len(row) for row in keys])
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    require(np.array_equal(data["ids"], ids) and data["hist"].shape == (len(ids), 13, 13)
            and data["sizes"].sum() == len(data["keys"]) == len(data["raw"])
            and data["counts"].shape == (len(data["keys"]), 14) and data["counts"].min() >= 0,
            "Ledger mismatch")
    owner = np.repeat(indices, data["sizes"])
    region, group = np.divmod(data["keys"], GROUPS)
    src, dest, _, _ = np.unravel_index(group, SHAPE)
    dst = QUERIES[dest]
    dense = np.asarray(meta["part"])[owner] == "dense"
    population = data["counts"].sum(1)
    require(np.all((region >= 0) & (region < 48) & (src != dst) & (data["raw"] > 0))
            and np.all(population[dense] == data["raw"][dense])
            and np.all((population[~dense] >= 2 * data["raw"][~dense]) &
                       (population[~dense] <= 3 * data["raw"][~dense])), "Invalid candidate support")
    data.update(owner=owner, region=region, group=group, src=src, dest=dest, dst=dst)
    return data


def fit(data):
    index = np.arange(len(data["group"]))
    counts = data["counts"][:, :13]
    events = np.column_stack([counts.sum(1), counts[index, data["dst"]], counts[index, data["src"]]])
    blocks = np.zeros((60, GROUPS, 3), np.int64)
    np.add.at(blocks, (np.repeat(np.arange(60), data["sizes"]), data["group"]), events)
    def deletions(values):
        total = values.sum(0, keepdims=True)
        return np.concatenate([total, total - values])
    hist = deletions(data["hist"])
    hits = hist.diagonal(axis1=1, axis2=2)
    union = hist.sum(1) + hist.sum(2) - hits
    require(union.min() > 0, "Empty fit union")
    iou = hits / union
    stats = deletions(blocks).reshape(61, *SHAPE, 3)
    parent = stats.sum((1, 4), keepdims=True)
    rate = parent[..., 1:] / parent[..., :1].clip(1)
    posterior = (stats[..., 1:] + 256 * rate) / (stats[..., :1] + 256)
    win, harm = posterior.reshape(61, GROUPS, 2).transpose(2, 0, 1)
    src, dest, _, _ = np.unravel_index(np.arange(GROUPS), SHAPE)
    dst = QUERIES[dest]
    gain = ((1 + iou[:, dst]) * win - iou[:, dst]) / union[:, dst]
    gain += (iou[:, src] - (1 + iou[:, src]) * harm) / union[:, src]
    support_count = blocks.sum(0)[:, 0]
    keep = (support_count > 0) & (gain.min(0) > 0)
    return dict(protocol=digest(PUBLIC / "protocol.json"), predictions=digest(PUBLIC / "frozen.json"),
                code=digest(Path(__file__)), fit=digest(FIT), shape=list(SHAPE),
                support=support_count.tolist(), lower=gain.min(0).tolist(), keep=keep.tolist())


def measures(hist, base, raw, valid, won, harmed, no_prediction, draws):
    truth = base.sum(2)
    tp = hist.diagonal(axis1=1, axis2=2)
    totals = hist.sum(1)
    union = truth + totals - tp
    iou = 100 * (draws @ tp) / (draws @ union).clip(1)
    labels = truth[:, QUERIES]
    positive = labels > 0
    recall = (tp[:, QUERIES] / labels.clip(1)).sum(1)
    alarms = (~positive) & (totals[:, QUERIES] >= 16)
    new = positive & no_prediction & (tp[:, QUERIES] > 0)
    values = dict(focus=iou[:, QUERIES].mean(1), full=iou.mean(1), net=draws @ (won - harmed),
                  recall=100 * (draws @ recall) / (draws @ positive.sum(1)).clip(1),
                  alarms=draws @ alarms.sum(1), new_hits=draws @ new.sum(1))
    results = dict(raw=int(raw), valid=int(valid), won=int(won.sum()), harmed=int(harmed.sum()),
                   iou=iou[0].tolist(), alarms_by_class=alarms.sum(0).tolist(),
                   new_by_class=new.sum(0).tolist())
    return values, results


def assess(data, votes, areas, base, subset, keep):
    rows = np.flatnonzero(subset)
    accepted = subset[data["owner"]] & keep[data["group"]]
    owner = (subset.cumsum() - 1)[data["owner"][accepted]]
    src, dst = data["src"][accepted], data["dst"][accepted]
    actions = votes[data["owner"][accepted], :, data["region"][accepted], data["dest"][accepted]]
    counts = data["counts"][accepted, :13]
    truth = base[subset].sum(2)[:, QUERIES]
    absent = areas[subset].sum(1) == 0
    draws = weights(len(rows))
    summaries, series = {}, {}
    for name, select in zip(ARMS, actions.T, strict=True):
        hist = base[subset].copy()
        changes = counts * select[:, None]
        columns = hist.transpose(0, 2, 1)
        np.add.at(columns, (owner, src), -changes)
        np.add.at(columns, (owner, dst), changes)
        require(hist.min() >= 0 and np.array_equal(hist.sum(2), base[subset].sum(2)), "Exchange drift")
        def count(classes):
            return np.bincount(owner, weights=changes[np.arange(len(changes)), classes], minlength=len(rows))
        won, harmed = count(dst), count(src)
        require(np.array_equal(np.trace(hist - base[subset], axis1=1, axis2=2), won - harmed), "Wrong net")
        series[name], summaries[name] = measures(hist, base[subset], data["raw"][accepted][select].sum(),
            changes.sum(), won, harmed, absent, draws)
        requests = votes[subset, ARMS.index(name)].any(2)
        summaries[name].update(windows=int(requests.sum()), footprint=int((requests @ np.bincount(REGIONS.ravel())).sum()))
    series["shift_median"] = {field: np.median([series[name][field] for name in SHIFTS], axis=0)
                              for field in series["aligned"]}
    summaries["shift_median"] = {}
    for name, values in series.items():
        summaries[name].update({field: interval(vector) for field, vector in values.items()})
    deltas = {name: {field: interval(vector - series[name][field]) for field, vector in series["aligned"].items()}
              for name in ("unchanged", "semantic", "shift_median", "half_turn", "all_regions")}
    return dict(images=len(rows), positive=int((truth > 0).sum()), negative=int((truth == 0).sum()),
                no_prediction=int((absent & (truth > 0)).sum()), arms=summaries, aligned_minus=deltas)


def run(stage, workers):
    train, votes, areas, tasks, meta = inputs()
    fitted = ledger(FIT, tasks, train, meta, workers, stage == "freeze")
    rule = fit(fitted)
    keep = np.asarray(rule["keep"])
    if stage == "freeze":
        save(LOCK, rule)
        print("PASS 60 fit images, accepted groups", keep.sum(), "/", (np.asarray(rule["support"]) > 0).sum())
        return
    require(compare(rule, read(LOCK)), "Different acceptance table")
    target = ledger(TARGET, tasks, ~train, meta, workers, stage == "score")
    with np.load(REFERENCE / "paired.npz", allow_pickle=False) as archive:
        ref = dict(archive)
    verify_reference(ref, meta)
    base = ref["hist"][:, 0]
    require(np.array_equal(fitted["hist"], base[train]) and np.array_equal(target["hist"], base[~train]),
            "Native histograms differ from R16")
    groups = {}
    for part in ("dense", "syn", "replica"):
        subset = ~train & (np.asarray(meta["part"]) == part)
        groups[part] = {}
        for mode, table in [("gated", keep), ("direct", np.ones_like(keep))]:
            stats = assess(target, votes, areas, base, subset, table)
            groups[part][mode] = stats
            print(part, mode, "three-class IoU", {name: round(stats["arms"][name]["focus"][0], 5)
                  for name in ("unchanged", "semantic", "aligned", "half_turn", "shift_median", "all_regions")})
            print("aligned minus", {name: np.round(stats["aligned_minus"][name]["focus"], 5).tolist()
                  for name in ("unchanged", "semantic", "shift_median")}, "full", stats["aligned_minus"]["unchanged"]["full"])
    primary = groups["dense"]["gated"]["aligned_minus"]
    screen = all(primary[name]["focus"][1] > 0 for name in ("unchanged", "semantic", "shift_median"))
    result = dict(groups=groups, screen=bool(screen and primary["unchanged"]["full"][0] >= 0),
                  target=digest(TARGET), acceptance=digest(LOCK), reference=digest(REFERENCE / "paired.npz"),
                  seed=1234, draws=10000)
    if stage == "score":
        save(METRICS, result)
    else:
        require(compare(result, read(METRICS)), "Changed R29 metrics")
    print("PASS", stage, "screen:", result["screen"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score", "verify"])
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.stage, args.workers)