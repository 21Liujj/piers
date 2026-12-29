"""Factor directed-pair quota allocation and within-pair ranking at a fixed image budget."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

import round41_location as audit
from round9_verify import weights, interval
from round11_active import ROOT, digest, read, require
from round11_lite import save
from round29_proposals import original
from round40_matched import LONGITUDE, WORDS, parent, signals
from round40_score import choices

PUBLIC = ROOT / "results/round42/i1_allocation"
MASKS = ROOT / "runs/round42/i1_allocation"
DESIGN = "4279a47ccbd629e8511ac1ecd1bb179b8f3a7842cfda6e29ec6b46018bcbb955"
ARMS = ["raw", "SS", "TS", "ST", "TT", *LONGITUDE, *WORDS]
MODEL = PUBLIC / "heads.json"
LOCK = PUBLIC / "predictions.json"
REPORT = PUBLIC / "metrics.json"


def specification():
    require(digest(PUBLIC / "design.json") == DESIGN and read(audit.LOCK)["protocol"] == audit.spec(),
            "Different R42 design or R41 lock")
    return dict(design=DESIGN, arms=ARMS, code=digest(Path(__file__)), parent=digest(parent.MODEL),
                pool=digest(audit.matched.LOCK), budgets=digest(audit.LOCK))


def select(pixels, pair, scores, budget):
    require(0 <= budget <= len(pair) and np.isfinite(scores).all(), "Infeasible image budget")
    def top(score):
        return np.lexsort((pixels, -score))[:budget]
    def quota(take):
        return np.bincount(pair[take], minlength=121)
    def rerank(score, limits):
        order = np.lexsort((pixels, -score, pair))
        sizes = np.bincount(pair, minlength=121)
        ranks = np.arange(len(order)) - np.repeat(sizes.cumsum() - sizes, sizes)
        return order[ranks < limits[pair[order]]]
    semantic, joint = scores[:2]
    ss, tt = top(semantic), top(joint)
    sem_quota, text_quota = quota(ss), quota(tt)
    ts, st = rerank(semantic, text_quota), rerank(joint, sem_quota)
    require(np.array_equal(quota(ts), text_quota) and np.array_equal(quota(st), sem_quota)
            and np.array_equal(np.sort(ss), np.sort(rerank(semantic, sem_quota)))
            and np.array_equal(np.sort(tt), np.sort(rerank(joint, text_quota))), "Quota/ranking mismatch")
    picks = [ss, ts, st, tt, *[top(score) for score in scores[3:]]]
    require(len(picks) == len(ARMS) - 1 and all(len(take) == budget for take in picks), "Unequal budget")
    return picks, int(np.abs(sem_quota - text_quota).sum() // 2)


def worker(task):
    key, reference, expected, grid, model, pool, budget, smoke = task
    require(key in model["evaluation"] and key not in model["train"], "Wrong fold")
    raw = original(key, reference)
    pixels, src, dst, _, _ = choices(key, pool, raw)
    posterior = parent.prior.posterior(key, expected).reshape(-1, 13)
    margin = -posterior[pixels, dst].astype(float) / 2048
    scores = signals(grid, pixels, src, dst, margin, model)
    picks, reallocated = select(pixels, src * 11 + dst, scores, budget)
    masks = np.broadcast_to(raw, (len(ARMS), *raw.shape)).copy()
    for mask, take in zip(masks[1:], picks, strict=True):
        mask.ravel()[pixels[take]] = dst[take]
    require(np.all((masks[1:] != raw).sum((1, 2)) == budget), "Wrong number of actual flips")
    if not smoke:
        with (MASKS / (key + ".npz")).open("xb") as stream:
            np.savez_compressed(stream, pred=masks)
    return dict(head=pool["head"], budget=budget, reallocated=reallocated,
                sha=sha256(masks.tobytes()).hexdigest())


def freeze(smoke, workers):
    settings = specification()
    items, grids, _, hashes, ids, head = parent.inputs()
    models = read(parent.MODEL)["heads"]
    pool = read(audit.matched.LOCK)["records"]
    actual = read(audit.LOCK)["records"]
    tasks = [(key, item[1][0], hashes[key], grid, models[fold], pool[key], actual[key]["transferred"], smoke)
             for key, item, grid, fold in zip(ids.tolist(), items, grids, head, strict=True)]
    if smoke:
        tasks = [tasks[index] for index in (0, 80, 180)]
    else:
        require(not LOCK.exists() and not MODEL.exists(), "Existing R42 model or predictions")
        MASKS.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(min(workers, len(tasks))) as executor:
        records = dict(zip([task[0] for task in tasks], executor.map(worker, tasks), strict=True))
    if not smoke:
        save(MODEL, settings)
        save(LOCK, dict(model=digest(MODEL), records=records))
    print("PASS", len(records), "images", len(ARMS) - 1, "rankers; budget / reallocated",
          sum(row["budget"] for row in records.values()), sum(row["reallocated"] for row in records.values()))


def split(values):
    ss, ts, st, tt = (values[key] for key in ("SS", "TS", "ST", "TT"))
    allocation = ((ts - ss) + (tt - st)) / 2
    location = ((st - ss) + (tt - ts)) / 2
    require(np.allclose(allocation + location, tt - ss, rtol=0, atol=1e-9), "Attribution error")
    return dict(allocation=allocation, location=location, interaction=tt - ts - st + ss, total=tt - ss)


def assess(hist, changes, area):
    draws = weights(len(hist))
    truth = hist[:, 0].sum(2)
    positive = truth[:, :11] > 0
    supported = positive & (area[:, :11] >= audit.guarded.MIN_SUPPORT)
    negative = ~positive
    raw_alarm = negative & (hist[:, 0].sum(1)[:, :11] >= audit.guarded.MIN_SUPPORT)
    require(not changes[:, 0, 0].any(), "Unedited reference changed")
    stats, by_image = {}, {}
    for index, arm in enumerate(ARMS):
        matrix = hist[:, index]
        tp = matrix.diagonal(axis1=1, axis2=2)
        pred = matrix.sum(1)
        iou = 100 * (draws @ tp) / (draws @ (truth + pred - tp)).clip(1)
        recall = 100 * tp[:, :11] / truth[:, :11].clip(1)
        by_image[arm] = recall.sum(1)
        alarm = negative & (pred[:, :11] >= audit.guarded.MIN_SUPPORT)
        stats[arm] = dict(recall=(draws @ by_image[arm]) / (draws @ positive.sum(1)), miou=iou.mean(1),
            supported_recall=(draws @ (recall * supported).sum(1)) / (draws @ supported.sum(1)),
            fp=draws @ (pred[:, :11] - tp[:, :11]).sum(1), alarms=draws @ alarm.sum(1),
            added=draws @ (alarm & ~raw_alarm).sum(1), valid=draws @ changes[:, index, 1],
            net=draws @ (changes[:, index, 2] - changes[:, index, 3]))
    for name, controls in (("word_median", WORDS), ("longitude_median", LONGITUDE)):
        stats[name] = {field: np.median([stats[key][field] for key in controls], axis=0) for field in stats["TT"]}
    results = {arm: {field: interval(value) for field, value in entry.items()} for arm, entry in stats.items()}
    effects = {field: {name: interval(values) for name, values in
               split({arm: entry[field] for arm, entry in stats.items()}).items()} for field in stats["TT"]}
    differences = {arm: {field: interval(values - stats[arm][field]) for field, values in stats["TT"].items()}
                   for arm in ("raw", "SS", "TS", "ST", "word_median", "longitude_median")}
    contribution = split(by_image)["allocation"]
    rng = np.random.default_rng(1234)
    samples = []
    for _ in range(10):
        block = rng.multinomial(len(hist), np.full(len(hist), 1 / len(hist)), 10000)
        samples.append((block @ contribution) / (block @ positive.sum(1)))
    return dict(images=len(hist), positive=int(positive.sum()), negative=int(negative.sum()),
                supported=int(supported.sum()), arms=results,
                effects=effects, tt_minus=differences,
                allocation_recall_100k=np.quantile(np.concatenate(samples), [.025, .975]).tolist())


def score(verify, workers):
    require(read(MODEL) == specification(), "R42 inputs changed")
    items, _, meta, _, ids, head = parent.inputs()
    hist, changes, area = parent.ledger(not verify, items, meta, ids, head, workers, PUBLIC, MASKS, ARMS)
    records = read(LOCK)["records"]
    totals = np.array([records[key]["budget"] for key in ids])
    allocated = np.array([records[key]["reallocated"] for key in ids])
    require(np.all(changes[:, 1:, 0] == totals[:, None]) and np.all(allocated <= totals), "Realized edit count")
    groups = {}
    for part in ("dense", "syn", "replica"):
        subset = np.asarray(meta["part"]) == part
        result = assess(hist[subset], changes[subset], area[subset])
        result.update(budget=int(totals[subset].sum()), reallocated=int(allocated[subset].sum()))
        groups[part] = result
        print(part, result["budget"], result["reallocated"], "recall", result["effects"]["recall"],
              "100k", result["allocation_recall_100k"])
        print("miou", result["effects"]["miou"])
        for arm in ["raw", "SS", "TS", "ST", "TT", "word_median", "longitude_median"]:
            print(arm, {key: round(value[0], 5) for key, value in result["arms"][arm].items()})
    results = dict(groups=groups, counts=digest(PUBLIC / "paired.npz"), seed=1234, draws=10000,
                   reference=digest(parent.prior.REFERENCE / "paired.npz"))
    if verify:
        require(parent.compare(results, read(REPORT)), "R42 replay changed")
    else:
        save(REPORT, results)
    print("PASS descriptive decomposition")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "freeze", "score", "verify"])
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.stage in ("smoke", "freeze"):
        freeze(args.stage == "smoke", args.workers)
    else:
        score(args.stage == "verify", args.workers)