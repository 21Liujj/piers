"""R28: evaluate independent localization and its use in matched-budget edits separately."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import copyfile

import numpy as np
from PIL import Image

import round27_i1_local as local
from round27_abstain import LOCK, select
from round28_grid_extract import (CLASSES, DESIGN, NAMES, OUT, PUBLIC, TEXT, WEIGHTS,
                                  digest, nominate, plan, read, require, save)

CONTROLS = ["uniform", "half_turn", "shift_median"]


def load(folder):
    plan()
    lock = read(folder / "frozen.json")
    require(lock["design"] == DESIGN and lock["weights"] == WEIGHTS
            and lock["code"] == digest(Path(__file__).with_name("round28_grid_extract.py"))
            and lock["grid"] == digest(folder / "grid.npz"), "Changed grid extraction")
    data, train, items, meta = local.inputs(local.PUBLIC)
    with np.load(folder / "grid.npz", allow_pickle=False) as grid:
        require(np.array_equal(grid["ids"], data["ids"]) and np.array_equal(grid["rgb"], data["rgb"])
                and grid["prompts"].tolist() == TEXT, "Different RGBs, order or prompts")
        scores, picks = nominate(grid["sim"])
        require(np.array_equal(picks, grid["picks"]) and picks.shape == (266, 5, CLASSES), "Nominations")
    return scores, picks, data, train, items, meta


def fit_edits(scores, data, train, folder):
    prior, _, record = select(data, train)
    require(local.compare(record, read(LOCK)), "R27 abstention quotas changed")
    quota = np.asarray(record["quota"])
    owner, group, lengths = (data[key] for key in ("owner", "group", "lengths"))
    src, dst = data["src"], data["dst"]
    use = train[owner]
    with np.load(local.PUBLIC / "fit.npz", allow_pickle=False) as archive:
        labels = archive["counts"]
    index = np.arange(len(labels))
    net = (labels[index, dst[use]] - labels[index, src[use]]) / local.SIZE
    _, fit_group, sizes = np.unique(group[use], return_inverse=True, return_counts=True)
    target = local.centered(net[:, None], fit_group.reshape(-1), sizes).ravel()

    tile_row, tile_col = np.divmod(data["tile"], 128)
    values = scores[owner, tile_row // 5, tile_col // 4]
    power = np.sqrt(np.mean(values ** 2, axis=1))
    index = np.arange(len(owner))
    contrasts = [values[index, (dst + shift) % CLASSES] - values[index, (src + shift) % CLASSES]
                 for shift in range(CLASSES)]
    require(np.allclose(np.sum(contrasts, axis=0), 0, atol=1e-12), "Incomplete word shifts")
    raw = np.column_stack([data["geom"], power, *contrasts])
    features = local.centered(raw, group, lengths)
    scale = features[use].std(0).clip(1e-6)
    features /= scale
    ranks = np.arange(len(owner)) - np.repeat(lengths.cumsum() - lengths, lengths)
    gates = np.zeros_like(prior)
    models = {}
    for position, name in enumerate(local.ARMS):
        columns = list(range(10 if position == 0 else 11))
        if position >= 2:
            columns.append(position + 9)
        design = features[:, columns]
        source = design[use]
        beta = np.linalg.solve(source.T @ source + local.RIDGE * np.eye(len(columns)), source.T @ target)
        score = design @ beta
        order = np.lexsort((data["tile"], -score, group))
        gates[position, order] = ranks < quota[group[order]]
        require(np.isfinite(score).all() and np.array_equal(
            np.bincount(group[gates[position]], minlength=len(quota)), quota), "Different edit budget")
        models[name] = dict(columns=columns, beta=beta.tolist())
    require(np.array_equal(gates[0], prior[0]), "Geometry control drift")
    gates.setflags(write=False)
    lock = dict(frozen=digest(folder / "frozen.json"), parent=digest(LOCK), code=digest(Path(__file__)),
                scale=scale.tolist(), arms=local.ARMS, models=models, shape=list(gates.shape),
                packed=np.packbits(gates).tobytes().hex(), fit_ids=data["ids"][train].tolist())
    return gates, lock


def cell_counts(item):
    key, hashes, _, path, expected, height, mapping = item
    pred = np.load(local.VIS / "d18" / (key + ".npy"), allow_pickle=False)
    raw = path.read_bytes()
    require(sha256(pred.tobytes()).hexdigest() == hashes[0] and sha256(raw).hexdigest() == expected,
            "Changed reference: " + key)
    with Image.open(BytesIO(raw)) as image:
        labels = np.asarray(image)
    require(labels.shape == (height, 2048) and labels.min() >= 0
            and np.all((labels < len(mapping)) | (labels == 255)), "Bad labels: " + key)
    lut = np.full(256, 255, np.uint8)
    lut[:len(mapping)] = mapping
    truth = lut[labels]
    rows = np.arange(height) * 400 // height
    cols = np.arange(2048) // 64
    cells = rows[:, None] // 80 * 32 + cols
    missed = (truth < CLASSES) & (pred[rows] != truth)
    flat = cells[missed] * CLASSES + truth[missed]
    hist = np.bincount(flat, minlength=160 * CLASSES).reshape(5, 32, CLASSES)
    canonical = np.arange(400)[:, None] // 80 * 32 + cols
    area = np.bincount((canonical * 13 + pred).ravel(), minlength=160 * 13).reshape(5, 32, 13)
    return hist, area[:, :, :CLASSES]


def macro(hits, denominator, draws):
    numer = draws @ hits
    supported = denominator > 0
    values = 100 * numer / denominator.clip(1)
    require(supported.any(1).all(), "No class with missed pixels")
    return (values * supported).sum(1) / supported.sum(1)


def retrieval(picks, missed, area):
    draws = local.weights(len(picks))
    total = missed.sum((1, 2))
    denominator = draws @ total
    positions = dict(aligned=picks, half_turn=(picks + 16) % 32, semantic=area.argmax(2))
    for shift, name in enumerate(local.SHIFTS, 1):
        positions[name] = np.roll(picks, -shift, axis=2)
    by_class, series, zero = {}, {}, {}
    empty = area.sum((1, 2)) == 0
    for name, indices in positions.items():
        hits = np.take_along_axis(missed, indices[:, :, None, :], axis=2).sum((1, 2))
        require((hits <= total).all(), "Captured more than available")
        series[name] = macro(hits, denominator, draws)
        by_class[name] = hits.sum(0).tolist()
        zero[name] = int(hits[empty].sum())
    series["uniform"] = np.full(len(draws), 100 / 32)
    series["shift_median"] = np.median([series[name] for name in local.SHIFTS], axis=0)
    contrasts = {name: local.interval(series["aligned"] - series[name]) for name in [*CONTROLS, "semantic"]}
    return dict(images=len(picks), missed=total.sum(0).tolist(), hits=by_class,
                no_prediction=dict(positive_queries=int((empty & (total > 0)).sum()),
                                   missed=int(total[empty].sum()), hits=zero),
                macro={name: local.interval(values) for name, values in series.items()},
                aligned_minus=contrasts)


def evaluate(picks, gates, data, train, items, meta, verify, workers):
    old = read(local.PUBLIC / "metrics.json")
    require(old["reference"] == digest(local.VISUAL / "paired.npz")
            and old["target"] == digest(local.PUBLIC / "target.npz"), "R27 evaluation drift")
    with np.load(local.VISUAL / "paired.npz", allow_pickle=False) as archive:
        full = dict(archive)
    local.verify_reference(full, meta)
    baseline = full["hist"][:, 0]
    with np.load(local.PUBLIC / "target.npz", allow_pickle=False) as archive:
        require(np.array_equal(archive["ids"], data["ids"][~train]), "Edit order")
        outcomes = np.zeros((len(data["owner"]), 14), np.int64)
        outcomes[~train[data["owner"]]] = archive["counts"]
    path = PUBLIC / "cells.npz"
    if not verify:
        require(not path.exists() and not (PUBLIC / "metrics.json").exists(), "Existing R28 score")
        with ProcessPoolExecutor(workers) as pool:
            counts = list(pool.map(cell_counts, [items[index] for index in np.flatnonzero(~train)]))
        missed, area = (np.stack(values) for values in zip(*counts))
    else:
        with np.load(path, allow_pickle=False) as archive:
            require(np.array_equal(archive["ids"], data["ids"][~train]), "Cell order")
            missed, area = archive["missed"], archive["area"]
    expected = baseline.sum(2) - baseline.diagonal(axis1=1, axis2=2)
    require(missed.shape == area.shape == (206, 5, 32, CLASSES) and missed.min() >= 0 and area.min() >= 0
            and np.array_equal(missed.sum((1, 2)), expected[~train, :CLASSES])
            and np.all(area.sum(3) <= 80 * 64), "Different d18 support")
    if not verify:
        with path.open("xb") as stream:
            np.savez_compressed(stream, ids=data["ids"][~train], missed=missed, area=area)
    groups = {}
    previous = read(local.PUBLIC / "abstain_metrics.json")["groups"]
    for part in ("dense", "syn", "replica"):
        subset = (np.asarray(meta["part"]) == part) & ~train
        positions = subset[~train]
        loc = retrieval(picks[subset], missed[positions], area[positions])
        edits = local.summarize(data, outcomes, gates, baseline, subset)
        require(local.compare(edits["arms"]["geometry"], previous[part]["arms"]["geometry"]),
                "R27 geometry results differ")
        groups[part] = dict(localization=loc, edits=edits)
        print(part, "capture", {name: round(loc["macro"][name][0], 4)
              for name in ["aligned", *CONTROLS, "semantic"]}, loc["aligned_minus"])
        print(part, "edited pixels", edits["edited_pixels"], "net", {name: edits["arms"][name]["net"][0]
              for name in ["geometry", "magnitude", "aligned", "shift_median"]},
              "mIoU delta", edits["aligned_minus"]["unchanged"]["miou"])
    main = groups["dense"]
    retrieval_ok = all(main["localization"]["aligned_minus"][name][1] > 0 for name in CONTROLS)
    effect = main["edits"]["aligned_minus"]
    edits_ok = all(effect[name]["net"][1] > 0 for name in local.REFS[:3]) and effect["unchanged"]["miou"][0] >= 0
    return dict(groups=groups, classes=NAMES if isinstance(NAMES, list) else list(NAMES), seed=1234,
                draws=10000, cells=digest(path), decisions=digest(PUBLIC / "decisions.json"),
                r27=digest(local.PUBLIC / "metrics.json"), localization_screen=retrieval_ok, edit_screen=edits_ok)


def run(stage, workers):
    folder = OUT if stage == "freeze" else PUBLIC
    scores, picks, data, train, items, meta = load(folder)
    gates, record = fit_edits(scores, data, train, folder)
    if stage == "freeze":
        require(not any((PUBLIC / name).exists() for name in ("decisions.json", "grid.npz", "frozen.json")),
                "Existing R28 decisions")
        for name in ("grid.npz", "frozen.json"):
            copyfile(OUT / name, PUBLIC / name)
            require(digest(OUT / name) == digest(PUBLIC / name), "Archive copy mismatch")
        save(PUBLIC / "decisions.json", record)
        print("PASS R28 locked", train.sum(), "fit images, per-arm actions", gates.sum(1).tolist())
        return
    require(local.compare(record, read(PUBLIC / "decisions.json")), "Changed ranks or decisions")
    result = evaluate(picks, gates, data, train, items, meta, stage == "verify", workers)
    if stage == "score":
        save(PUBLIC / "metrics.json", result)
    else:
        require(local.compare(result, read(PUBLIC / "metrics.json")), "Different R28 results")
    print("PASS", stage, "localization:", result["localization_screen"], "edits:", result["edit_screen"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score", "verify"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.stage, args.workers)