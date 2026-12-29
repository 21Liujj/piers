"""Exact uniform-budget integration for linear pixel and positive-query rewards."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path

import numpy as np

import round40_matched as pool
import round40_score as paired
from round42_allocation import ARMS, LONGITUDE, ROOT, WORDS, digest, interval, parent, read, require, save, split, weights

PUBLIC = ROOT / "results/round43/i1_prefix"
LOCK = PUBLIC / "ranks.json"
COUNTS = PUBLIC / "paired.npz"
REPORT = PUBLIC / "metrics.json"
POLICIES = ARMS[1:]


def transfer_ranks(pair, allocation, placement):
    slots = np.argsort(pair[allocation], kind="stable")
    locations = placement[np.argsort(pair[placement], kind="stable")]
    ranks = np.empty(len(pair), np.int32)
    ranks[locations] = slots + 1
    return ranks


def check():
    cases = 0
    for size in range(5):
        orders = [np.asarray(order, int) for order in permutations(range(size))]
        for labels in product(range(2), repeat=size):
            pair = np.asarray(labels, int)
            for allocation, placement in product(orders, repeat=2):
                rank = transfer_ranks(pair, allocation, placement)
                times = np.zeros(size, int)
                for budget in range(size + 1):
                    chosen = np.zeros(size, bool)
                    for group in (0, 1):
                        quota = int((pair[allocation[:budget]] == group).sum())
                        chosen[placement[pair[placement] == group][:quota]] = True
                    require(np.array_equal(chosen, rank <= budget), "Prefix selection error")
                    times += chosen
                require(np.array_equal(times, size + 1 - rank), "Integrated budget error")
                cases += 1
    print("PASS exact prefix identity", cases, "partitions and order pairs")


def protocol():
    require(digest(PUBLIC / "design.json") == "bbda2d5b6262ff7ddb1f1c1330e6d1cb03568e3a59694203cc42a60f4620d6e3"
            and read(pool.LOCK)["protocol"] == pool.protocol(), "Changed design or candidates")
    return dict(design=digest(PUBLIC / "design.json"), pool=digest(pool.LOCK), arms=POLICIES,
                code=digest(Path(__file__)), parent=digest(Path(paired.__file__)))


def worker(task):
    item, grid, expected, model, record, locked = task
    key = item[0]
    require(key in model["evaluation"] and key not in model["train"], "Wrong OOF model")
    raw = paired.original(key, item[1][0])
    pixels, src, dst, _, _ = paired.choices(key, record, raw)
    pair = src * 11 + dst
    logits = parent.prior.posterior(key, expected).reshape(-1, 13)
    margin = -logits[pixels, dst].astype(float) / 2048
    scores = pool.signals(grid, pixels, src, dst, margin, model)
    orders = [np.lexsort((pixels, -score)) for score in scores]
    semantic, joint = orders[:2]
    def direct(order):
        result = np.empty(len(pair), np.int32)
        result[order] = np.arange(1, len(pair) + 1)
        return result
    ranks = np.stack([direct(semantic), transfer_ranks(pair, joint, semantic),
                      transfer_ranks(pair, semantic, joint), direct(joint), *map(direct, orders[3:])])
    size = len(pair)
    require(ranks.shape == (len(POLICIES), size) and np.all(np.sort(ranks, axis=1) == np.arange(1, size + 1)),
            "Incomplete rank permutation")
    fingerprint = dict(candidates=size, sha=sha256(ranks.astype("<i4").tobytes()).hexdigest())
    if locked is None:
        return fingerprint
    require(fingerprint == locked, "Different ranks: " + key)
    truth = parent.prior.truth(item)
    assignment = np.full(raw.size, -1, np.int32)
    assignment[pixels] = np.arange(size)
    projected = assignment.reshape(raw.shape)[np.arange(len(truth)) * 400 // len(truth)]
    valid = (truth < 13) & (projected >= 0)
    index = projected[valid]
    labels = truth[valid]
    won = index[labels == dst[index]]
    harmed = index[labels == src[index]]
    def tally(indices, category):
        return np.stack([(size + 1 - ranks[:, indices[category[indices] == channel]]).sum(1, dtype=np.int64)
                         for channel in range(11)], axis=1)
    return np.stack([tally(won, dst), tally(harmed, src)])


def assess(tallies, sizes, truth):
    draws = weights(len(sizes))
    positive = truth > 0
    net = (tallies[:, 0] - tallies[:, 1]) / (sizes[:, None, None] + 1)
    recall = 100 * (net / truth[:, None].clip(1) * positive[:, None]).sum(2)
    results = {}
    for name, values in (("recall", (draws @ recall) / (draws @ positive.sum(1))[:, None]),
                         ("net", draws @ net.sum(2))):
        series = dict(zip(POLICIES, values.T, strict=True))
        for key, controls in (("word_median", WORDS), ("longitude_median", LONGITUDE)):
            series[key] = np.median([series[arm] for arm in controls], axis=0)
        effects = split(series)
        effects["allocation_minus_location"] = effects["allocation"] - effects["location"]
        results[name] = dict(versus_raw={key: interval(vector) for key, vector in series.items()},
            effects={key: interval(vector) for key, vector in effects.items()},
            tt_minus={key: interval(series["TT"] - series[key]) for key in ("SS", "word_median", "longitude_median")})
        print(name, "delta from raw", np.round([series[arm][0] for arm in POLICIES[:4]], 5),
              "effects", {key: np.round(vector, 5).tolist() for key, vector in results[name]["effects"].items()})
    return dict(images=len(sizes), candidates=int(sizes.sum()), positive=int(positive.sum()), **results)


def run(stage, workers):
    spec = protocol()
    items, grids, meta, hashes, ids, heads = parent.inputs()
    if stage != "verify":
        records = read(pool.LOCK)["records"]
        models = read(parent.MODEL)["heads"]
        locked = None if stage == "freeze" else read(LOCK)
        require((locked is None and not LOCK.exists()) or (locked is not None and not COUNTS.exists()
                and locked["protocol"] == spec), "Existing outputs or changed model")
        tasks = [(item, grid, hashes[key], models[head], records[key], None if locked is None else locked["records"][key])
                 for item, grid, key, head in zip(items, grids, ids, heads, strict=True)]
        with ProcessPoolExecutor(workers) as executor:
            values = list(executor.map(worker, tasks))
        if stage == "freeze":
            save(LOCK, dict(protocol=spec, records=dict(zip(ids.tolist(), values, strict=True))))
            print("PASS rank lock", len(values), "images", sum(row["candidates"] for row in values), "candidates")
            return
        with COUNTS.open("xb") as stream:
            np.savez_compressed(stream, ids=ids, tallies=np.stack(values), lock=digest(LOCK))
    locked = read(LOCK)
    require(locked["protocol"] == spec and list(locked["records"]) == ids.tolist(), "Different rank lock")
    sizes = np.array([locked["records"][key]["candidates"] for key in ids])
    with np.load(COUNTS, allow_pickle=False) as archive:
        require(archive["lock"].item() == digest(LOCK) and np.array_equal(archive["ids"], ids), "Wrong counts")
        tallies = archive["tallies"]
    parts, reference_ids, _, hist, _, _ = paired.ledger(False, 1)
    require(np.array_equal(ids, reference_ids) and tallies.shape == (len(ids), 2, len(POLICIES), 11)
            and np.all(tallies >= 0), "Unpaired data")
    truth = hist[:, 0].sum(2)[:, :11]
    require(np.all(tallies[:, 0] <= (sizes[:, None, None] + 1) * truth[:, None]), "Impossible gains")
    groups = {}
    for part in ("dense", "syn", "replica"):
        use = parts == part
        print(part)
        groups[part] = assess(tallies[use], sizes[use], truth[use])
    result = dict(groups=groups, counts=digest(COUNTS), reference=digest(paired.COUNTS), seed=1234, draws=10000)
    if stage == "score":
        save(REPORT, result)
    else:
        require(parent.compare(result, read(REPORT)), "Prefix replay changed")
    print("PASS exact budget integration", stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check", "freeze", "score", "verify"])
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.stage == "check":
        check()
    else:
        run(args.stage, args.workers)