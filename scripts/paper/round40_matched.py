"""Label-free, image- and directed-pair-matched ranking on frozen R37 features."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

import round37_oof as parent
from round11_active import ROOT, digest, read, require
from round11_lite import save
from round38_guard import MIN_SUPPORT

PUBLIC = ROOT / "results/round40/i1_matched"
OUT = ROOT / "runs/round40/i1_matched"
LOCK = PUBLIC / "decisions.json"
DESIGN = "2ca2227f000179c010726765a1f3553f6dbacd7f47036e2d0d287452f75f04f6"
OFFSETS = (1, 4, 8, 16, 24, 28, 31)
LONGITUDE = [f"roll_{offset}" for offset in OFFSETS]
WORDS = [f"word_{offset}" for offset in range(1, 11)]
ARMS = ["raw", "semantic", "joint", "text_only", *LONGITUDE, *WORDS]
LIMIT = int(np.log(2) * 2048)


def protocol():
    require(digest(PUBLIC / "design.json") == DESIGN and LIMIT == 1419 and MIN_SUPPORT == 16,
            "Different ranking design")
    return dict(design=DESIGN, arms=ARMS, code=digest(Path(__file__)), source=digest(parent.MODEL),
                reference=digest(parent.LOCK), posterior=digest(parent.prior.LOCK), grid=digest(parent.prior.GRID / "grid.npz"))


def candidates(values):
    logits = values.reshape(-1, 13)
    winner = logits.argmax(1)
    area = np.bincount(winner, minlength=13)
    require(np.all(logits[np.arange(len(logits)), winner] == 0), "Expected winner-relative scores")
    indices = np.flatnonzero((logits >= -LIMIT).sum(1) >= 2)
    current = winner[indices]
    scores = logits[indices]
    scores[np.arange(len(indices)), current] = -32768
    runner = scores.argmax(1)
    margin = -scores[np.arange(len(indices)), runner].astype(float) / 2048
    eligible = (current < 11) & (runner < 11) & (area[current] >= MIN_SUPPORT) & (area[runner] >= MIN_SUPPORT)
    return winner.astype(np.uint8), indices[eligible], current[eligible], runner[eligible], margin[eligible]


def rank(pair, indices, scores):
    counts = np.bincount(pair, minlength=121)
    quota = counts // 2
    ranks = np.arange(len(pair)) - np.repeat(counts.cumsum() - counts, counts)
    masks = np.zeros((len(ARMS), len(pair)), bool)
    require(scores.shape == (len(ARMS) - 1, len(pair)) and np.isfinite(scores).all(), "Bad scores")
    for arm, values in enumerate(scores, 1):
        order = np.lexsort((indices, -values, pair))
        take = ranks < quota[pair[order]]
        masks[arm, order[take]] = True
        require(np.array_equal(np.bincount(pair[masks[arm]], minlength=121), quota), "Transfer mismatch")
    return masks, counts


def signals(grid, indices, src, dst, margin, head):
    rows, cols = np.divmod(indices, 2048)
    semantic = -head["beta"] * margin
    index = np.arange(len(indices))
    def contrast(signal, shift=0):
        return head["alpha"] * (signal[index, (dst + shift) % 11] - signal[index, (src + shift) % 11])
    aligned = parent.prior.interpolate(grid, rows, cols)
    text = contrast(aligned)
    scores = [semantic, semantic + text, text]
    for offset in OFFSETS:
        displaced = parent.prior.interpolate(grid, rows, (cols - 64 * offset) % 2048)
        scores.append(semantic + contrast(displaced))
    scores.extend(semantic + contrast(aligned, shift) for shift in range(1, 11))
    return np.stack(scores)


def worker(task):
    key, expected, reference, grid, head, model, smoke = task
    require(key in model["evaluation"] and key not in model["train"], "Train/evaluation overlap")
    values = parent.prior.posterior(key, expected)
    raw, indices, src, dst, margin = candidates(values)
    require(sha256(raw.tobytes()).hexdigest() == reference and np.all((margin > 0) & (margin <= np.log(2)))
            and np.all(src != dst) and np.all(np.diff(indices) > 0), "Wrong semantic candidates")
    scores = signals(grid, indices, src, dst, margin, model)
    masks, counts = rank(src * 11 + dst, indices, scores)
    if smoke:
        transfers = (counts // 2).reshape(11, 11)
        expected_area = np.bincount(raw, minlength=13)
        expected_area[:11] += transfers.sum(0) - transfers.sum(1)
        for selected in masks[1:]:
            test = raw.copy()
            test[indices[selected]] = dst[selected]
            require(np.array_equal(np.bincount(test, minlength=13), expected_area), "Area check")
    info = dict(head=int(head), candidates=len(indices), budget=int(masks[1].sum()), transfers=counts.tolist())
    if not smoke:
        path = OUT / (key + ".npz")
        with path.open("xb") as stream:
            np.savez_compressed(stream, indices=indices.astype(np.int32), src=src.astype(np.uint8),
                                dst=dst.astype(np.uint8), selected=np.packbits(masks, axis=1))
        info["sha"] = digest(path)
    return info


def run(smoke, workers):
    spec = protocol()
    items, grids, _, hashes, ids, heads = parent.inputs()
    models = read(parent.MODEL)
    require(parent.compare(models, parent.heads(grids, ids, heads, workers)), "Source coefficients changed")
    tasks = [(key, hashes[key], item[1][0], grid, head, models["heads"][head], smoke)
             for key, item, grid, head in zip(ids.tolist(), items, grids, heads, strict=True)]
    if smoke:
        tasks = [tasks[index] for index in (0, 80, 180)]
    else:
        require(not LOCK.exists(), "Existing R40 decisions")
        OUT.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(min(workers, len(tasks))) as pool:
        records = dict(zip([task[0] for task in tasks], pool.map(worker, tasks), strict=True))
    if not smoke:
        save(LOCK, dict(protocol=spec, records=records))
    print("PASS", len(records), "images", len(ARMS) - 1, "rankers; candidates",
          sum(row["candidates"] for row in records.values()), "edits/ranker", sum(row["budget"] for row in records.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "freeze"])
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    run(args.stage == "smoke", args.workers)