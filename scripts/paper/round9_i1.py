"""Frozen R9 mask repair on the 11 mutually exclusive DensePASS queries.

python scripts/paper/round9_i1.py predict --workers 5
python scripts/paper/round9_i1.py score --workers 5

The two passes are separate. Both profiles are frozen before either is scored.
Sparse is primary. Dense reuses the same 100 panoramas. Historical R8 results
informed the design, so this is development evidence. No target fitting.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "runs/round3"
OUT = ROOT / "runs/round9/i1"
PROFILES = ("sparse", "dense")
ARMS = ("prior", "guided", "consistency", "projection_base", "projection_limited",
        "intersection", "seeded", "dilated", "support_projection", "strict", "repair")
STRATA = ("all", "none", "single", "multi")
CLASSES = 11
CFG = dict(radius=128, local=4, weak=.25, strong=.5, seed=1234, draws=10000, min_pixels=16)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def components(mask):
    """8-connected components on a cylinder, joining across either seam diagonal."""
    import cv2
    n, cc = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if n <= 2 or not (mask[:, 0].any() and mask[:, -1].any()):
        return n, cc
    parent = np.arange(n, dtype=np.int32)

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    left, right = cc[:, 0], cc[:, -1]
    for a, b in ((left, right), (left[1:], right[:-1]), (left[:-1], right[1:])):
        for i in np.flatnonzero((a > 0) & (b > 0) & (a != b)):
            parent[root(a[i])] = root(b[i])
    # Some component IDs can be retired, so n is an upper bound for bincount.
    return n, np.asarray([root(i) for i in range(n)], dtype=np.int32)[cc]


def window(mask, r, expand=False):
    """The horizontal coordinate wraps around. The vertical coordinate does not."""
    import cv2
    m = np.pad(mask.astype(np.uint8), ((0, 0), (r, r)), mode="wrap")
    size = (2*r + 1, 2*r + 1)
    if expand:
        out = cv2.dilate(m, np.ones(size, np.uint8), borderType=cv2.BORDER_CONSTANT,
                         borderValue=0)
        return out[:, r:-r].astype(bool)
    return cv2.boxFilter(m, cv2.CV_32F, size, normalize=False,
                         borderType=cv2.BORDER_CONSTANT)[:, r:-r]


def infer(mask, base, limited):
    """A positive can reach beyond its text mask only along a semantic component
    with a shared seed, or inside a fixed square dilation of that class mask.
    Neither route can invent a completely absent query. The local rescue uses
    the original text support and can disagree with the frozen semantic output.
    """
    cls = np.arange(CLASSES)[:, None, None]
    projected, original = limited[None] == cls, base[None] == cls
    anchor = mask & projected
    supported = anchor.any(0)
    edited = (limited != base) & supported
    initial = mask & original
    use = (mask.sum(0) > 1) & (initial.any(0) | edited)
    r8 = np.where(use[None], np.where(edited[None], anchor, initial), mask)
    seeded, dilated = np.zeros_like(mask), np.zeros_like(mask)
    strength = np.zeros(base.shape, np.float32)
    winner = np.full(base.shape, 255, np.uint8)
    for c, text in enumerate(mask):
        seed = anchor[c]
        if not text.any():
            continue
        dilated[c] = projected[c] & window(text, CFG["radius"], expand=True)
        if not seed.any():
            continue
        n, region = components(projected[c])
        hit = np.bincount(region[seed], minlength=n) > 0
        seeded[c] = hit[region]
        # A text island with little overlap may be an unrelated object.
        # Require agreement both inside its component and in a local window.
        # Normalizing by text area avoids suppressing thin structures.
        n, island = components(text)
        area = np.bincount(island.ravel(), minlength=n)
        mass = np.bincount(island[seed], minlength=n)
        purity = (mass / np.maximum(area, 1)).astype(np.float32)
        near = window(seed, CFG["local"])
        y, x = np.where(text & ~supported & (near > 0))
        if not len(y):
            continue
        total = window(text, CFG["local"])[y, x]
        vote = np.minimum(purity[island[y, x]], near[y, x] / total)
        best = strength[y, x]
        # Ties abstain. An equally strong third class must also abstain.
        winner[y, x] = np.where(vote > best, c, np.where(vote == best, 255, winner[y, x]))
        strength[y, x] = np.maximum(best, vote)
    same = seeded | dilated
    extra = (winner[None] == cls) & (strength[None] >= CFG["weak"])
    strict = anchor | extra
    # Where the same support already admits another semantic class, a stronger
    # text vote is required. Text/semantic agreement is always protected.
    replace = extra.any(0) & (~same.any(0) | (strength >= CFG["strong"]))
    repair = np.where(replace[None], extra, same)
    if (np.any(anchor & ~repair) or np.any(repair & ~(same | mask))
            or np.any(strict & ~mask) or np.any(repair.sum(0) > 1)
            or np.any(repair.any((1, 2)) & ~mask.any((1, 2)))):
        raise ValueError("Violation of seed, support or exclusivity constraint")
    return dict(prior=mask, consistency=r8, projection_base=original, projection_limited=projected,
                intersection=anchor, seeded=seeded, dilated=dilated, support_projection=same,
                strict=strict, repair=repair)


def predict(job):
    import cv2
    cv2.setNumThreads(1)
    folder, profile, key = job
    src = SRC / profile / (key + ".npz")
    digest = sha(src)
    meta = read(src.with_suffix(".json"))
    if digest != meta["output_sha256"] or meta.get("ground_truth_reads") or meta.get("weights_updated"):
        raise ValueError(f"Invalid input {src}")
    with np.load(src, allow_pickle=False) as f:
        mask, guided = [np.unpackbits(f[k], axis=2, count=2048).astype(bool)
                        for k in ("bounded", "guided")]
        base, limited = f["base"], f["limited"]
    if (base.shape != (400, 2048) or limited.shape != base.shape or mask.shape != (11, *base.shape)
            or guided.shape != mask.shape or max(base.max(), limited.max()) >= 13):
        raise ValueError("Unexpected R3 geometry or label")
    start = time.perf_counter()
    arms = infer(mask, base, limited)
    elapsed = time.perf_counter() - start
    arms["guided"] = guided
    dst = folder / profile / src.name
    with dst.open("xb") as f:
        np.savez_compressed(f, **{m: np.packbits(arms[m], axis=2) for m in ARMS})
    return dict(key=key, source=digest, sha=sha(dst), all_arms_seconds=elapsed,
                coverage=np.bincount(mask.sum(0, dtype=np.uint8).clip(max=2).ravel(),
                                     minlength=3).tolist())


def freeze(out, pool):
    import cv2
    ids = read(SRC / "protocol.json")["ids"]
    if len(set(ids)) != 100 or len(ids) != 100:
        raise ValueError("DensePASS100 expected")
    out.mkdir(exist_ok=False, parents=True)
    save(out / "protocol.json", dict(ids=ids, profiles=PROFILES, arms=ARMS, strata=STRATA,
         code=sha(Path(__file__)), numpy=np.__version__, opencv=cv2.__version__, config=CFG,
         scope="Historical development set. No new labels, fitting, network calls or semantic edits.",
         source=sha(SRC / "protocol.json"),
         primary="sparse repair minus intersection, pooled 11-class macro IoU over all valid pixels",
         secondary="same-support projection, R8 consistency and unrestricted projections, dense replay",
         strata_rule="0,1,>=2 positive bounded masks per pixel before repair",
         support="text mask OR seeded semantic component OR radius-128 dilation of text mask"))
    records = {}
    for p in PROFILES:
        (out / p).mkdir()
        records[p] = list(pool.map(predict, [(out, p, k) for k in ids]))
        print("frozen", p, len(records[p]), flush=True)
    save(out / "frozen.json", dict(protocol=sha(out / "protocol.json"), records=records))


def assess(job):
    from round6_joint_score import label
    out, profile, record, meta = job
    path = out / profile / (record["key"] + ".npz")
    if sha(path) != record["sha"]:
        raise ValueError("Mask changed")
    gt = label(profile, meta)
    with np.load(path, allow_pickle=False) as f:
        return counts(f, gt)


def counts(f, gt):
    """Keep TP/FP/FN on every image and region. Region membership never uses GT."""
    def unpack(name):
        return np.unpackbits(f[name], axis=2, count=gt.shape[1]).astype(bool)
    prior = unpack("prior")
    region = prior.sum(0, dtype=np.uint8).clip(max=2)
    valid = gt != 255
    sizes = np.bincount(region[valid], minlength=3)
    y, x = np.where(gt < CLASSES)
    c = gt[y, x]
    code = region[y, x] * CLASSES + c
    pos = np.bincount(code, minlength=3*CLASSES).reshape(3, CLASSES)
    stats = []
    for arm in ARMS:
        pred = unpack(arm) if arm != "prior" else prior
        tp = np.bincount(code[pred[c, y, x]], minlength=3*CLASSES).reshape(3, CLASSES)
        pc, py, px = np.where(pred & valid[None])
        area = np.bincount(region[py, px]*CLASSES + pc, minlength=3*CLASSES).reshape(3, CLASSES)
        stats.append(np.stack([tp, area-tp, pos-tp], axis=1))
    a = np.stack(stats)
    return np.concatenate([a.sum(1, keepdims=True), a], axis=1), np.r_[sizes.sum(), sizes]


def ratio(x, y):
    return 100 * x / np.maximum(y, 1)


def metrics(a, w, full):
    pooled = (w @ a.reshape(len(a), -1)).reshape(len(w), 3, CLASSES)
    t, f, n = pooled.transpose(1, 0, 2)
    iou = ratio(t, t+f+n)
    tp, fp, fn = [z.sum(1) for z in (t, f, n)]
    d = dict(mask11=iou.mean(1), precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
             tp=tp, fp=fp, fn=fn)
    extra = dict(iou=iou[0].tolist(), tp_fp_fn=pooled[0].astype(int).tolist())
    if full:
        t, f, n = a.transpose(1, 0, 2)
        pos = (t+n) > 0
        negative = ~pos
        fp16 = negative & (t+f >= CFG["min_pixels"])
        empty = pos & (t+f < CFG["min_pixels"])
        def total(z):
            return w @ z.sum(1)
        d.update(positive_iou=total(ratio(t, t+f+n)) / np.maximum(total(pos), 1),
                 positive_recall=total(ratio(t, t+n)) / np.maximum(total(pos), 1),
                 negative_fpr=ratio(total(fp16), total(negative)),
                 negative_any=ratio(total(negative & (f > 0)), total(negative)),
                 negative_pixels=total(negative * f), near_empty_rate=ratio(total(empty), total(pos)))
        extra.update(positive=int(pos.sum()), negative=int(negative.sum()),
                     negative_fp16=int(fp16.sum()), near_empty=int(empty.sum()),
                     negative_by_class=negative.sum(0).tolist(), fp16_by_class=fp16.sum(0).tolist())
    return d, extra


def summarize(a, sizes, names=ARMS, target="repair"):
    k = len(a)
    w = np.vstack([np.ones(k), np.random.default_rng(CFG["seed"]).multinomial(
        k, np.full(k, 1/k), CFG["draws"])])
    result = dict(images=k, paired_draws=CFG["draws"], code=sha(Path(__file__)),
        notes=["Percentages, pooled macro IoU over fixed 11 classes (zero for empty union).",
               "Micro precision and recall. Whole-image negative query means zero class GT.",
               "Negative FPR uses >=16 predicted valid pixels. near_empty uses <16 on positives.",
               "Contrasts are paired point differences and unadjusted percentile 95% intervals.",
               "Dense and sparse are matched replays on the same development images."],
        strata={})
    for i, group in enumerate(STRATA):
        dist, arms, contrasts = {}, {}, {}
        for j, name in enumerate(names):
            d, extra = metrics(a[:, j, i], w, group == "all")
            dist[name] = d
            arms[name] = {**{m: float(v[0]) for m, v in d.items()}, **extra}
        for name in names:
            if name == target:
                continue
            diffs = {}
            for m, v in dist[target].items():
                delta = v - dist[name][m]
                diffs[m] = [float(delta[0]), *np.quantile(delta[1:], [.025, .975]).tolist()]
            diffs["iou_delta"] = (np.array(arms[target]["iou"])-arms[name]["iou"]).tolist()
            contrasts[target+"-"+name] = diffs
        result["strata"][group] = dict(valid_pixels=int(sizes[:, i].sum()), arms=arms,
                                       contrasts=contrasts)
    return result


def score(out, pool):
    cfg, frozen = read(out / "protocol.json"), read(out / "frozen.json")
    ids = cfg["ids"]
    if (sha(out / "protocol.json") != frozen["protocol"] or cfg["code"] != sha(Path(__file__))
            or len(ids) != 100 or len(set(ids)) != 100 or cfg["config"] != CFG
            or any([r["key"] for r in frozen["records"][p]] != ids for p in PROFILES)):
        raise ValueError("Changed protocol, code or image list")
    from round6_joint_score import ground, SCORER
    for p in PROFILES:
        truth = ground(p)
        if set(ids) != set(truth):
            raise ValueError("GT identity mismatch")
        jobs = [(out, p, r, truth[r["key"]]) for r in frozen["records"][p]]
        a, sizes = map(np.stack, zip(*pool.map(assess, jobs)))
        if not np.array_equal(a[:, :, 0], a[:, :, 1:].sum(2)):
            raise ValueError("Disjoint strata failed to reconstruct the full result")
        dest = out / p / "score"
        dest.mkdir()
        np.savez_compressed(dest / "per_image.npz", ids=ids, arms=ARMS, strata=STRATA,
                            tp_fp_fn=a, valid_pixels=sizes)
        report = summarize(a, sizes)
        report.update(profile=p, counts=sha(dest / "per_image.npz"),
                      frozen=sha(out / "frozen.json"), scorer=sha(SCORER / "SCORER_ONLY_INDEX.json"))
        save(dest / "metrics.json", report)
        for group in ("all", "multi"):
            section = report["strata"][group]
            print(p, group, {m: round(v["mask11"], 4) for m, v in section["arms"].items()},
                  section["contrasts"]["repair-intersection"]["mask11"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "score"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        (freeze if args.stage == "predict" else score)(args.out, workers)
