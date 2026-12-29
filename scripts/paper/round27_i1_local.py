"""R27: paired local edits; fit, lock and score are separate CPU stages."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import copyfile

import numpy as np
from PIL import Image

from round9_verify import interval, replay, weights
from round10_presence import RIDGE
from round10_risk import folds
from round16_labels import jobs, verify as verify_reference
from round20_i1_wild import compare
from round27_local_extract import (C, DESIGN, OUT, PUBLIC, ROOT, SIZE, TEXT, TILES,
                                   VIS, VISUAL, WEIGHTS, digest, plan, read, require, save)

SHIFTS = ["shift_" + str(index) for index in range(1, C)]
ARMS = ["geometry", "magnitude", "aligned", *SHIFTS]
REFS = ["geometry", "magnitude", "shift_median", "unchanged"]


def inputs(folder):
    spec = plan()
    lock = read(folder / "frozen.json")
    require(spec["models"] == ARMS[:3] and spec["seed"] == 1234 and spec["draws"] == 10000
            and lock["design"] == DESIGN and lock["weights"] == WEIGHTS and RIDGE == 4
            and lock["features"] == digest(folder / "features.npz")
            and lock["reference"] == digest(VISUAL / "frozen.json")
            and lock["code"] == digest(Path(__file__).with_name("round27_local_extract.py"))
            and lock["candidates"] == digest(Path(__file__).with_name("round11_i1_local_extract.py")),
            "R27 extractor or design mismatch")
    items, meta = jobs(VISUAL, ROOT.parent / "data")
    with np.load(folder / "features.npz", allow_pickle=False) as archive:
        data = dict(archive)
    rows = read(VISUAL / "protocol.json")["rows"]
    require(data["ids"].tolist() == meta["ids"] and data["prompts"].tolist() == TEXT
            and data["rgb"].tolist() == [row["rgb"] for row in rows]
            and data["pred_sha"].tolist() == [item[1][0] for item in items], "Wrong cohort")
    parts = np.asarray(meta["part"])
    dense = parts == "dense"
    fold = folds(data["ids"][dense].tolist())
    require(fold.tolist() == read(ROOT / "results/round11/i1/protocol.json")["folds"]
            and (fold < 3).sum() == 60, "Source split changed")
    train = np.zeros(len(parts), bool)
    train[dense] = fold < 3
    offsets, pair, tile, pixels = (data[key] for key in ("offsets", "pair", "tile", "pixels"))
    sizes = np.diff(offsets)
    require(len(sizes) == len(parts) and offsets[0] == 0 and offsets[-1] == len(pair)
            and np.all((sizes >= 0) & (sizes <= 32)) and pixels.shape == (len(pair), SIZE)
            and data["geom"].shape == (len(pair), 10) and np.isfinite(data["geom"]).all()
            and data["sim"].shape == (len(pair), 2, C) and np.max(np.abs(data["sim"])) <= 1.0001,
            "Action layout")
    owner = np.repeat(np.arange(len(parts)), sizes)
    src, dst = np.divmod(pair, C)
    group, lengths = np.unique(owner * C * C + pair, return_inverse=True, return_counts=True)[1:]
    group = group.reshape(-1)
    require(np.all((src != dst) & (src >= 0) & (src < C)) and np.all((lengths % 2 == 0) & (lengths <= 8))
            and np.unique(group * TILES + tile).size == len(tile)
            and np.all((pixels >= 0) & (pixels < 400 * 2048))
            and np.all(pixels // 2048 // 16 * 128 + pixels % 2048 // 16 == tile[:, None])
            and np.unique(owner[:, None] * (400 * 2048) + pixels).size == pixels.size,
            "Groups or pixels overlap")
    data.update(owner=owner, src=src, dst=dst, group=group, lengths=lengths)
    return data, train, items, meta


def label_job(task):
    item, pixels, donor = task
    key, hashes, _, path, expected, height, mapping = item
    pred = np.load(VIS / "d18" / (key + ".npy"), allow_pickle=False)
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected and sha256(pred.tobytes()).hexdigest() == hashes[0]
            and np.all(pred.ravel()[pixels] == donor[:, None]), "Bad image pairing: " + key)
    with Image.open(BytesIO(raw)) as image:
        labels = np.asarray(image)
    require(labels.shape == (height, 2048) and labels.min() >= 0
            and np.all((labels < len(mapping)) | (labels == 255)), "Invalid labels: " + key)
    lut = np.full(256, 255, np.uint8)
    lut[:len(mapping)] = mapping
    assignment = np.full(pred.size, -1, np.int32)
    assignment[pixels] = np.arange(len(pixels))[:, None]
    native = assignment.reshape(400, 2048)[np.arange(height) * 400 // height]
    edited = native >= 0
    actual = lut[labels[edited]]
    counts = np.bincount(native[edited] * 14 + np.minimum(actual, 13), minlength=len(pixels) * 14)
    return counts.reshape(-1, 14)


def collect(data, items, selected, workers):
    tasks = []
    for index in np.flatnonzero(selected):
        span = slice(*data["offsets"][index:index+2])
        tasks.append((items[index], data["pixels"][span], data["src"][span]))
    with ProcessPoolExecutor(workers) as pool:
        return np.concatenate(list(pool.map(label_job, tasks)))


def centered(values, groups, lengths):
    totals = np.zeros((len(lengths), values.shape[1]))
    np.add.at(totals, groups, values)
    return values - (totals / lengths[:, None])[groups]


def fit(data, train, fit_counts):
    src, dst, group, lengths = (data[key] for key in ("src", "dst", "group", "lengths"))
    use = train[data["owner"]]
    require(fit_counts.shape == (int(use.sum()), 14) and np.all(fit_counts.sum(1) == SIZE)
            and fit_counts.min() >= 0, "Fit action support")
    selected = np.arange(len(fit_counts))
    outcome = (fit_counts[selected, dst[use]] - fit_counts[selected, src[use]]) / SIZE
    fit_group, fit_sizes = np.unique(group[use], return_inverse=True, return_counts=True)[1:]
    target = centered(outcome[:, None], fit_group.reshape(-1), fit_sizes).ravel()
    change = data["sim"][:, 0].astype(float) - data["sim"][:, 1]
    strength = np.sqrt(np.mean(change ** 2, axis=1))
    index = np.arange(len(group))
    contrasts = [change[index, (dst + shift) % C] - change[index, (src + shift) % C]
                 for shift in range(C)]
    require(np.allclose(np.sum(contrasts, axis=0), 0, atol=1e-12), "Prompt permutation")
    raw = np.column_stack([data["geom"], strength, *contrasts])
    features = centered(raw, group, lengths)
    scale = features[use].std(0).clip(1e-6)
    features /= scale
    models, decisions = {}, []
    for arm_index, name in enumerate(ARMS):
        columns = list(range(10 if arm_index == 0 else 11))
        if arm_index >= 2:
            columns.append(arm_index + 9)
        design = features[:, columns]
        source = design[use]
        beta = np.linalg.solve(source.T @ source + RIDGE * np.eye(len(columns)), source.T @ target)
        score = design @ beta
        order = np.lexsort((data["tile"], -score, group))
        ranks = np.arange(len(group)) - np.repeat(lengths.cumsum() - lengths, lengths)
        keep = np.zeros(len(score), bool)
        keep[order] = ranks < lengths[group[order]] // 2
        require(np.isfinite(score).all() and np.array_equal(np.bincount(group[keep]), lengths // 2),
                "Unequal group budget")
        decisions.append(keep)
        models[name] = dict(columns=columns, coefficients=beta.tolist())
    gates = np.stack(decisions)
    gates.setflags(write=False)
    record = dict(design=DESIGN, code=digest(Path(__file__)), frozen=digest(PUBLIC / "frozen.json"),
                  fit=digest(PUBLIC / "fit.npz"), arms=ARMS, models=models, scale=scale.tolist(),
                  train_ids=data["ids"][train].tolist(), shape=list(gates.shape),
                  packed=np.packbits(gates).tobytes().hex())
    return gates, record


def freeze(workers):
    data, train, items, _ = inputs(OUT)
    require(not any((PUBLIC / path).exists() for path in ("features.npz", "frozen.json", "fit.npz",
                                                          "decisions.json")), "Existing R27 fit")
    counts = collect(data, items, train, workers)
    for name in ("features.npz", "frozen.json"):
        copyfile(OUT / name, PUBLIC / name)
        require(digest(OUT / name) == digest(PUBLIC / name), "Archive drift")
    with (PUBLIC / "fit.npz").open("xb") as stream:
        np.savez_compressed(stream, counts=counts, ids=data["ids"][train])
    gates, record = fit(data, train, counts)
    save(PUBLIC / "decisions.json", record)
    print("PASS source lock", train.sum(), "images", len(counts), "fit actions", gates.shape,
          "per-arm edits", gates.sum(1).tolist())


def summarize(data, outcomes, gates, baseline, subset):
    use = subset[data["owner"]]
    owner = (np.cumsum(subset) - 1)[data["owner"][use]]
    src, dst = data["src"][use], data["dst"][use]
    labels = outcomes[use, :13]
    index = np.arange(len(labels))
    n_images = int(subset.sum())
    before = baseline[subset]
    draws = weights(n_images)
    arms = ["unchanged", *ARMS]
    masks = np.vstack([np.zeros(len(labels), bool), gates[:, use]])
    matrices, observations = [], {}
    for name, edit in zip(arms, masks):
        hist = before.copy()
        moved = labels * edit[:, None]
        columns = hist.transpose(0, 2, 1)
        np.add.at(columns, (owner, src), -moved)
        np.add.at(columns, (owner, dst), moved)
        require(hist.min() >= 0 and np.array_equal(hist.sum(2), before.sum(2)), "Invalid exchange")
        matrices.append(hist)
        def per_image(values):
            return np.bincount(owner, weights=values, minlength=n_images)
        won = per_image(moved[index, dst])
        lost = per_image(moved[index, src])
        require(np.array_equal(won - lost, np.trace(hist - before, axis1=1, axis2=2)), "Net mismatch")
        observations[name] = dict(won=draws @ won, harmed=draws @ lost, net=draws @ (won - lost),
            valid=draws @ per_image(moved.sum(1)), changed_vs_geometry=draws @ per_image(edit != masks[1]))
    paired = np.stack(matrices, axis=1).reshape(n_images, len(arms), 169)
    scores = replay(paired, arms, draws)
    for name in arms:
        observations[name]["miou"] = scores[name]
    observations["shift_median"] = {field: np.median([observations[name][field] for name in SHIFTS], axis=0)
                                     for field in observations["aligned"]}
    report = {name: {field: interval(values) for field, values in stats.items()}
              for name, stats in observations.items()}
    contrasts = {name: {field: interval(values - observations[name][field])
                        for field, values in observations["aligned"].items()} for name in REFS}
    return dict(images=n_images, active_images=int(np.unique(owner).size), actions=len(labels),
                edited_pixels=int(masks[1].sum() * SIZE), arms=report, aligned_minus=contrasts)


def score(verify, workers):
    data, train, items, meta = inputs(PUBLIC)
    with np.load(PUBLIC / "fit.npz", allow_pickle=False) as archive:
        require(np.array_equal(archive["ids"], data["ids"][train]), "Fit IDs")
        gates, record = fit(data, train, archive["counts"])
    require(compare(record, read(PUBLIC / "decisions.json")), "Different source fit or decisions")
    path = PUBLIC / "target.npz"
    if not verify:
        require(not path.exists() and not (PUBLIC / "metrics.json").exists(), "Existing R27 score")
        labels = collect(data, items, ~train, workers)
        with path.open("xb") as stream:
            np.savez_compressed(stream, counts=labels, ids=data["ids"][~train])
    with np.load(path, allow_pickle=False) as archive:
        require(np.array_equal(archive["ids"], data["ids"][~train]), "Target IDs")
        labels = archive["counts"]
    test = ~train[data["owner"]]
    parts = np.asarray(meta["part"])
    dense = parts[data["owner"][test]] == "dense"
    support = labels.sum(1)
    require(labels.shape == (int(test.sum()), 14) and labels.min() >= 0 and np.all(support[dense] == SIZE)
            and np.all((2 * SIZE <= support[~dense]) & (support[~dense] <= 3 * SIZE)), "Target support")
    outcomes = np.zeros((len(test), 14), np.int64)
    outcomes[test] = labels
    with np.load(VISUAL / "paired.npz", allow_pickle=False) as archive:
        full = dict(archive)
    verify_reference(full, meta)
    groups = {}
    for part in ("dense", "syn", "replica"):
        stats = summarize(data, outcomes, gates, full["hist"][:, 0], (parts == part) & ~train)
        groups[part] = stats
        print(part, stats["images"], stats["actions"], stats["edited_pixels"])
        for name in ["unchanged", *ARMS[:3], "shift_median"]:
            print(name, {field: round(values[0], 6) for field, values in stats["arms"][name].items()})
        print("aligned net contrasts", {name: stats["aligned_minus"][name]["net"] for name in REFS})
    primary = groups["dense"]["aligned_minus"]
    passed = all(primary[name]["net"][1] > 0 for name in REFS[:3]) and primary["unchanged"]["miou"][0] >= 0
    result = dict(groups=groups, screen=passed, target=digest(path), reference=digest(VISUAL / "paired.npz"),
                  decisions=digest(PUBLIC / "decisions.json"), seed=1234, draws=10000)
    if verify:
        require(compare(result, read(PUBLIC / "metrics.json")), "R27 results differ")
    else:
        save(PUBLIC / "metrics.json", result)
    print("PASS", "verify" if verify else "score", "positive screen:", passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score", "verify"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.workers)
    else:
        score(args.stage == "verify", args.workers)