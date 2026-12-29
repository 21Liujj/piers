"""Conditional location audit of the already frozen R38 treatment; not a new policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

import round38_guard as guarded
import round40_matched as matched
import round40_score as previous
from round11_active import ROOT, digest, read, require
from round11_lite import save
from round40_matched import ARMS, parent, signals

PUBLIC = ROOT / "results/round41/i1_decompose"
OUT = ROOT / "runs/round41/i1_decompose/replay"
DESIGN = "4661a8b34c217ccb28edc5fa56169c512921d2a42e29e657528a7621e22b0d1b"
LOCK = PUBLIC / "decisions.json"
COUNTS = PUBLIC / "paired.npz"
REPORT = PUBLIC / "metrics.json"


def spec():
    require(digest(PUBLIC / "design.json") == DESIGN and read(matched.LOCK)["protocol"] == matched.protocol()
            and read(guarded.MODEL) == guarded.model(), "Changed design or parent")
    return dict(design=DESIGN, code=digest(Path(__file__)), pool=digest(matched.LOCK),
                original=digest(guarded.LOCK), scoring=digest(Path(previous.__file__)), arms=ARMS)


def worker(task):
    key, reference, grid, expected, model, pool, record, smoke = task
    require(key in model["evaluation"] and key not in model["train"] and record["head"] == pool["head"],
            "Incorrect fold")
    with np.load(guarded.MASKS / (key + ".npz"), allow_pickle=False) as source:
        masks = source["pred"]
    require(sha256(masks.tobytes()).hexdigest() == record["sha"] and
            sha256(masks[0].tobytes()).hexdigest() == reference, "Original decision drift")
    raw, actual = masks[:2].reshape(2, -1)
    pixels, src, dst, _, _ = previous.choices(key, pool, raw)
    eligible = (actual[pixels] == src) | (actual[pixels] == dst)
    pixels, src, dst = (values[eligible] for values in (pixels, src, dst))
    transferred = actual[pixels] == dst
    pair = 11 * src + dst
    counts = np.bincount(pair, minlength=121)
    quota = np.bincount(pair[transferred], minlength=121)
    logits = parent.prior.posterior(key, expected).reshape(-1, 13)
    margin = -logits[pixels, dst].astype(float) / 2048
    scores = signals(grid, pixels, src, dst, margin, model)
    ranks = np.arange(len(pair)) - np.repeat(counts.cumsum() - counts, counts)
    active = np.zeros((len(ARMS), len(pair)), bool)
    for arm, score in enumerate(scores, 1):
        order = np.lexsort((pixels, -score, pair))
        active[arm, order] = ranks < quota[pair[order]]
    rows, cols = np.divmod(pixels, 2048)
    full = logits[pixels].astype(float) * model["beta"] / 2048
    full[:, :11] += model["alpha"] * parent.prior.interpolate(grid, rows, cols)
    winner = full.argmax(1)
    allowed = np.bincount(raw, minlength=13)[winner] >= guarded.MIN_SUPPORT
    require(np.array_equal(np.where(allowed, winner, src), actual[pixels]), "R38 multiclass mismatch: " + key)
    joint = ARMS.index("joint")
    pair_only_difference = int(np.count_nonzero(active[joint] != transferred))
    active[joint] = transferred
    anchor = actual.copy()
    anchor[pixels] = src
    pred = np.broadcast_to(anchor, (len(ARMS), len(raw))).copy()
    pred[0] = raw
    target_area = np.bincount(actual, minlength=13)
    for arm, selection in enumerate(active[1:], 1):
        pred[arm, pixels[selection]] = dst[selection]
        require(np.array_equal(np.bincount(pair[selection], minlength=121), quota)
                and np.array_equal(np.bincount(pred[arm], minlength=13), target_area), "Different transfer totals")
    require(np.array_equal(actual, pred[ARMS.index("joint")]), "Changed R38 treatment")
    pred = pred.reshape(len(ARMS), 400, 2048)
    member = np.count_nonzero(pred != pred[1], axis=(1, 2))
    info = dict(head=record["head"], fixed=int(np.count_nonzero(anchor != raw)),
                third=int((~eligible).sum()), eligible=len(pixels), transferred=int(transferred.sum()),
                pair_only_difference=pair_only_difference,
                exchangeable=int(quota[quota < counts].sum()), membership=member.tolist(),
                sha=sha256(pred.tobytes()).hexdigest())
    if not smoke:
        with (OUT / (key + ".npz")).open("xb") as stream:
            np.savez_compressed(stream, pred=pred)
    return info


def freeze(smoke, workers):
    settings = spec()
    items, grids, _, hashes, ids, head = parent.inputs()
    models = read(parent.MODEL)["heads"]
    old = read(guarded.LOCK)["records"]
    candidates = read(matched.LOCK)["records"]
    tasks = [(key, item[1][0], grid, hashes[key], models[fold], candidates[key], old[key], smoke)
             for key, item, grid, fold in zip(ids.tolist(), items, grids, head, strict=True)]
    if smoke:
        tasks = [tasks[index] for index in (0, 80, 180)]
    else:
        require(not LOCK.exists(), "Existing R41 masks")
        OUT.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(min(workers, len(tasks))) as pool:
        records = dict(zip([task[0] for task in tasks], pool.map(worker, tasks), strict=True))
    if not smoke:
        save(LOCK, dict(protocol=settings, records=records))
    print("PASS R38 exact reconstruction", len(records), {key: sum(row[key] for row in records.values())
          for key in ("fixed", "eligible", "transferred", "exchangeable")})


def ledger(create, workers):
    items, _, meta, _, ids, head = parent.inputs()
    frozen = read(LOCK)
    records = frozen["records"]
    require(frozen["protocol"] == spec() and list(records) == ids.tolist()
            and [row["head"] for row in records.values()] == head.tolist(), "Changed records")
    if create:
        require(not COUNTS.exists() and not REPORT.exists(), "Existing results")
        tasks = [(OUT / (key + ".npz"), item, records[key]["sha"], len(ARMS)) for key, item in zip(ids, items)]
        with ProcessPoolExecutor(workers) as pool:
            hist, changes, area = (np.stack(values) for values in zip(*pool.map(parent.collect, tasks)))
        difference = np.asarray([row["membership"] for row in records.values()])
        changes = np.concatenate([changes, difference[:, :, None]], axis=2)
        with COUNTS.open("xb") as stream:
            np.savez_compressed(stream, ids=ids, hist=hist, changes=changes, area=area, lock=digest(LOCK))
    with np.load(COUNTS, allow_pickle=False) as archive:
        require(archive["lock"].item() == digest(LOCK) and np.array_equal(archive["ids"], ids), "Different ledger")
        hist, changes, area = archive["hist"], archive["changes"], archive["area"]
    with np.load(guarded.COUNTS, allow_pickle=False) as old:
        require(np.array_equal(ids, old["ids"]) and np.array_equal(area, old["area"])
                and np.array_equal(hist[:, [0, 2]], old["hist"][:, :2]), "R38 prediction accounting changed")
    total = np.array([row["fixed"] + row["transferred"] for row in records.values()])
    hits = hist.trace(axis1=2, axis2=3)
    require(np.all(changes[:, 1:, 0] == total[:, None]) and hist.min() >= 0
            and np.all(hist.sum(3) == hist[:, :1].sum(3)) and np.array_equal(
                hits - hits[:, :1], changes[:, :, 2] - changes[:, :, 3]), "Native accounting")
    return np.asarray(meta["part"]), ids, head, hist, changes, area, list(records.values())


def sensitivity(hist, area, head, supported_only):
    truth = hist[:, 0].sum(2)[:, :11]
    include = (truth > 0) & ((area[:, :11] >= 16) if supported_only else True)
    tp = hist.diagonal(axis1=-2, axis2=-1)[:, :, :11]
    benefit = 100 * (tp[:, 2] - tp[:, 1]) * include / truth.clip(1)
    mass = benefit.sum(1)
    count = include.sum(1)
    loo = (mass.sum() - mass) / (count.sum() - count)
    rng = np.random.default_rng(1234)
    samples = []
    for _ in range(10):
        draws = rng.multinomial(len(head), np.full(len(head), 1 / len(head)), 10000)
        samples.append((draws @ mass) / (draws @ count))
    return dict(point=float(mass.sum() / count.sum()), interval100k=np.quantile(np.concatenate(samples), [.025, .975]).tolist(),
                leave_one=[float(loo.min()), float(loo.max())], contribution=(benefit.sum(0) / count.sum()).tolist(),
                folds=[float(mass[head == fold].sum() / count[head == fold].sum()) for fold in np.unique(head)])


def summarize(hist, changes):
    draws = previous.weights(len(hist))
    truth = hist[:, 0].sum(2)
    positive = truth[:, :11] > 0
    ref_alarm = ~positive & (hist[:, 0].sum(1)[:, :11] >= guarded.MIN_SUPPORT)
    stats = {}
    for index, name in enumerate(ARMS):
        matrix = hist[:, index]
        hits = matrix.diagonal(axis1=1, axis2=2)
        prediction = matrix.sum(1)
        iou = 100 * (draws @ hits) / (draws @ (truth + prediction - hits)).clip(1)
        alarms = ~positive & (prediction[:, :11] >= guarded.MIN_SUPPORT)
        recall = (hits[:, :11] / truth[:, :11].clip(1)).sum(1)
        _, valid, won, lost, _ = changes[:, index].T
        stats[name] = dict(recall=100 * (draws @ recall) / (draws @ positive.sum(1)), miou=iou.mean(1),
            net=draws @ (won - lost), fp=draws @ (prediction[:, :11] - hits[:, :11]).sum(1),
            valid=draws @ valid, alarms=draws @ alarms.sum(1), added=draws @ (alarms & ~ref_alarm).sum(1))
    for name, controls in (("word_median", matched.WORDS), ("longitude_median", matched.LONGITUDE)):
        stats[name] = {field: np.median([stats[arm][field] for arm in controls], axis=0) for field in stats["joint"]}
    results = {name: {key: previous.interval(value) for key, value in metrics.items()} for name, metrics in stats.items()}
    contrasts = {name: {key: previous.interval(value - stats[name][key]) for key, value in stats["joint"].items()}
                 for name in ("raw", *previous.CONTROLS, "text_only", "roll_16")}
    return dict(images=len(hist), positive=int(positive.sum()), arms=results, joint_minus=contrasts)


def score(verify, workers):
    parts, ids, head, hist, changes, area, records = ledger(not verify, workers)
    old_parts, old_ids, _, old_hist, _, old_area = previous.ledger(False, 1)
    require(np.array_equal(ids, old_ids) and np.array_equal(parts, old_parts) and np.array_equal(area, old_area),
            "Different R40 population")
    groups = {}
    for part in ("dense", "syn", "replica"):
        use = parts == part
        block = summarize(hist[use], changes[use])
        block["r40_sensitivity"] = sensitivity(old_hist[use], area[use], head[use], True)
        block["sensitivity"] = sensitivity(hist[use], area[use], head[use], False)
        block["coverage"] = {key: sum(row[key] for row, include in zip(records, use) if include)
                             for key in ("fixed", "third", "transferred", "exchangeable", "pair_only_difference")}
        base, sem, joint = (block["arms"][name] for name in ("raw", "semantic", "joint"))
        effects = {}
        for field in ("recall", "miou", "net", "fp"):
            total = joint[field][0] - base[field][0]
            spatial = block["joint_minus"]["semantic"][field][0]
            other = sem[field][0] - base[field][0]
            require(abs(total - spatial - other) < 1e-8, "Decomposition mismatch")
            effects[field] = dict(total=total, spatial=spatial, remainder=other)
        require(abs(effects["recall"]["spatial"] - block["sensitivity"]["point"]) < 1e-8, "Query decomposition")
        block["effects"] = effects
        groups[part] = block
        print(part, block["coverage"], effects)
        print("recall location vs semantic", block["joint_minus"]["semantic"]["recall"],
              "100k", block["sensitivity"]["interval100k"], "R40 100k", block["r40_sensitivity"]["interval100k"])
    result = dict(groups=groups, counts=digest(COUNTS), first=digest(previous.COUNTS),
                  guard=digest(guarded.COUNTS), seed=1234, draws=10000)
    if verify:
        require(parent.compare(result, read(REPORT)), "Different attribution")
    else:
        save(REPORT, result)
    print("PASS conditional attribution")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "freeze", "score", "verify"])
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.stage in ("smoke", "freeze"):
        freeze(args.stage == "smoke", args.workers)
    else:
        score(args.stage == "verify", args.workers)