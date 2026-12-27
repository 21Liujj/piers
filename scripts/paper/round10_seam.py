"""Offline budget replay on the R9 center action, with pre-view features only.

Run fit, predict and score in separate processes. The verify stage works on
the compact archive using only NumPy and the paired R9 head histograms.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path

for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[env] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "runs/round9"
OUT = ROOT / "runs/round10/seam"
N = dict(fit=86, syn=80, repeat=80, dense=100)
BUDGETS = (25, 50, 75)
REGIONS = ("full", "seam128", "core32")
FIELDS = ["entropy", "direction_tv", "low_margin", "edge_entropy", "edge_tv",
          "cross_seam_tv", "adjacent_tv"] + ["mass_" + str(i) for i in range(13)]
POLICIES = ("entropy", "direction_tv", "pixel_gain", "iou_gain")
LAMBDA = .5
SEED = 1234
DRAWS = 10000


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def read(path):
    return json.loads(path.read_bytes())


def manifest():
    from round9_heads import manifest as original
    rows = original()
    parts = {a: [r for r in rows if r["part"] == a] for a in N}
    check(all(len(parts[a]) == len({r["route"] for r in parts[a]}) == n
              for a, n in N.items()), "Cohort size or location mismatch")
    check(len({r["image_id"] for r in rows}) == sum(N.values()), "Duplicate images")
    check([r["route"] for r in parts["syn"]] == [r["route"] for r in parts["repeat"]],
          "Different repeat sites")
    return parts


def pred_features(p, tv):
    # The original base probability crop has 256 columns on either side of
    # the wrap. Limit all summaries to 128 columns on either side.
    check(p.shape == (13, 400, 512) and tv.shape == (400, 512), "Input size")
    p = p[:, :, 128:384].astype(np.float32)
    tv = tv[:, 128:384].astype(np.float64)
    norm = p.sum(0)
    check(np.max(abs(norm-1)) < .005 and p.min() >= 0 and tv.min() >= 0 and tv.max() <= 1.005,
          "Invalid probabilities")
    p /= norm
    ent = -(p * np.log(p.clip(1e-8))).sum(0) / np.log(13)
    top = np.partition(p, -2, axis=0)[-2:]
    neighbor = .5 * np.abs(np.diff(p, axis=2)).sum(0)
    core = slice(96, 160)
    return np.array([ent.mean(), tv.mean(), 1-(top[1]-top[0]).mean(),
                     ent[:, core].mean(), tv[:, core].mean(),
                     neighbor[:, 127].mean(), neighbor.mean(),
                     *p.mean((1, 2), dtype=float)], dtype=float)


def raw(row):
    filename = R / ("repeat" if row["part"] == "repeat" else "views") / (row["image_id"]+".npz")
    check(digest(filename) == row["meta"]["raw"], "R9 view changed")
    return filename


def before(row):
    check(row["part"] != "fit", "Evaluation features only")
    # The digest checks file integrity. No q, old, predictions or GT are
    # decoded for evaluation until AFTER the plans have been frozen.
    with np.load(raw(row), allow_pickle=False) as z:
        return pred_features(z["p"], z["tv"])


def example(job):
    from round9_fusion import label, COLS
    row, ref = job
    check(row["part"] == "fit", "Training only")
    y = label(ref)[:, COLS[128:384]]
    valid = y != 255
    offset = y[valid].astype(np.int32) * 13
    ii = np.arange(len(y)) * 400 // len(y)
    with np.load(raw(row), allow_pickle=False) as z:
        x = pred_features(z["p"], z["tv"])
        p = z["base"][:, COLS[128:384]]
        q = z["q"][:, :, 128:384].astype(np.float32)
        q /= q.sum(0).clip(1e-8)
        hist = np.stack([np.bincount(offset + a[ii][valid], minlength=169)
                         for a in (p, q.argmax(0))])
    return x, hist


def stats(hist):
    cm = hist.reshape(*hist.shape[:-1], 13, 13)
    t = np.diagonal(cm, axis1=-2, axis2=-1)
    return np.stack((t, cm.sum(-2) + cm.sum(-1) - t), -2).astype(float)


def fit_model(x, hist):
    # Linearize the pooled 13-class mIoU at the no-action mean matrix.
    # A batch of n scales this derivative by 1/n, immaterial for ranking.
    before_stats, after_stats = stats(hist).transpose(1, 0, 2, 3)
    t, u = before_stats.mean(0)
    dt, du = (after_stats - before_stats).transpose(1, 0, 2)
    grad = np.divide(dt*u - t*du, u*u, out=np.zeros_like(dt), where=u > 0)
    target = np.column_stack((100*dt.sum(1)/hist[:, 0].sum(1), 100*grad.mean(1)))
    mu, sd = x.mean(0), x.std(0).clip(.005)
    z = (x - mu) / sd
    w = np.linalg.solve(z.T@z + len(z)*LAMBDA*np.eye(z.shape[1]), z.T@(target-target.mean(0)))
    return dict(mu=mu.tolist(), sd=sd.tolist(), weights=w.tolist(), bias=target.mean(0).tolist(),
                mean_tp=t.tolist(), mean_union=u.tolist())


def fit(workers):
    from round9_fusion import truth
    rows = manifest()["fit"]
    OUT.mkdir(parents=True, exist_ok=False)
    save(OUT/"protocol.json", dict(
        code=digest(Path(__file__)), views=digest(R/"views/complete.json"),
        repeat=digest(R/"repeat/complete.json"), fields=FIELDS, ridge=LAMBDA,
        fit_routes=[r["route"] for r in rows], fit_ids=[r["image_id"] for r in rows],
        budgets=BUDGETS, seed=SEED, bootstrap=DRAWS, policies=POLICIES,
        action="Exactly k images receive the fixed R9 center crop. Others retain the R9 base.",
        primary="SynPASS syn, seam128, 25 percent: iou_gain minus entropy (percentage points).",
        target="First variation of 13-class pooled seam mIoU about the training mean base confusion.",
        scope="Exploratory replay on historical data. No new forwards or measured runtime savings. "
              "Repeat and syn share sites. R9 held-out images never train the ridge."))
    gt = truth(rows, True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        items = pool.map(example, [(r, gt[r["image_id"]]) for r in rows])
        x, h = (np.stack(v) for v in zip(*items))
    model = fit_model(x, h)
    np.savez_compressed(OUT/"train.npz", x=x, hist=h)
    save(OUT/"model.json", dict(model=model, train=digest(OUT/"train.npz"),
                                protocol=digest(OUT/"protocol.json")))
    print("fit", len(x), "locations", flush=True)


def order(x, model, ids):
    z = (x - np.asarray(model["mu"])) / np.asarray(model["sd"])
    gain = z @ model["weights"] + model["bias"]
    scores = np.column_stack((x[:, :2], gain))
    check(np.isfinite(scores).all(), "Nonfinite score")
    return np.stack([np.lexsort((ids, -v)) for v in scores.T]), scores


def predict(workers):
    parts = manifest()
    info = read(OUT/"model.json")
    proto = read(OUT/"protocol.json")
    check(info["protocol"] == digest(OUT/"protocol.json") and proto["code"] == digest(Path(__file__))
          and proto["views"] == digest(R/"views/complete.json")
          and proto["repeat"] == digest(R/"repeat/complete.json"), "Frozen fit mismatch")
    files = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for part in ("syn", "repeat", "dense"):
            rows = parts[part]
            ids = [r["image_id"] for r in rows]
            routes = [r["route"] for r in rows]
            check(not set(routes).intersection(proto["fit_routes"]), "Fit leakage")
            x = np.stack(list(pool.map(before, rows)))
            rank, scores = order(x, info["model"], ids)
            path = OUT/(part+"_plan.npz")
            with path.open("xb") as f:
                np.savez_compressed(f, x=x, order=rank, scores=scores, ids=ids, routes=routes)
            files[part] = digest(path)
            print("planned", part, len(rows), flush=True)
    save(OUT/"frozen.json", dict(files=files, model=digest(OUT/"model.json")))


def iou(block):
    t, u = block.reshape(-1, 2, 13).transpose(1, 0, 2)
    return 100*np.divide(t, u, out=np.zeros_like(t), where=u > 0).mean(1)


def interval(d):
    return [float(d[0]), *np.quantile(d[1:], [.025, .975]).tolist()]


def choose(w, rank, k):
    # Re-rank the resampled locations for each bootstrap replicate.
    # A duplicated location may straddle the cutoff. Select exactly k copies.
    counts = w[:, rank]
    selected = np.minimum(counts, (k-counts.cumsum(1)+counts).clip(0))
    check(np.all(selected.sum(1) == k), "Budget violation")
    return selected[:, np.argsort(rank)]


def summarize(hist, rank):
    n = len(hist)
    check(hist.shape == (n, 2, 3, 169) and hist.min() >= 0, "Histogram shape")
    gt = hist.reshape(n, 2, 3, 13, 13).sum(-1)
    check(np.array_equal(gt[:, 0], gt[:, 1]), "Unpaired class mass")
    base, after = stats(hist).reshape(n, 2, -1).transpose(1, 0, 2)
    inc = after - base
    rng = np.random.default_rng(SEED)
    w = np.vstack([np.ones(n, dtype=int), rng.multinomial(n, np.full(n, 1/n), DRAWS)])
    rand = rng.random((DRAWS, n)).argsort(1).argsort(1)
    baseline, total_inc = w @ base, w @ inc
    result = {}
    for pct in BUDGETS:
        k = n*pct//100
        choices = {name: choose(w, idx, k) for name, idx in zip(POLICIES, rank)}
        counts = {name: baseline+c@inc for name, c in choices.items()}
        counts.update(base=baseline, all_center=baseline+total_inc,
                      uniform_cm=baseline+(k/n)*total_inc)
        random_counts = baseline[:1] + (rand < k).astype(float) @ inc
        result[str(pct)] = dict(k=k, budget_forwards=18*n+k, regions={})
        for j, region in enumerate(REGIONS):
            sl = slice(26*j, 26*(j+1))
            score = {a: iou(v[:, sl]) for a, v in counts.items()}
            random_score = iou(random_counts[:, sl])
            diff = {a+"-"+b: interval(score[a]-score[b]) for a in POLICIES
                    for b in ("base", "uniform_cm", "entropy", "direction_tv", "pixel_gain") if a != b}
            result[str(pct)]["regions"][region] = dict(
                mIoU={a:float(v[0]) for a, v in score.items()}, delta_pp=diff,
                random_mean=float(random_score.mean()),
                random_range95=np.quantile(random_score, [.025, .975]).tolist(),
                random_ge_rate={a:float((1+(random_score >= score[a][0]).sum())/(DRAWS+1))
                                for a in POLICIES})
    return result


def close(a, b):
    if isinstance(b, dict):
        check(a.keys() == b.keys(), "Report keys")
        for k in b:
            close(a[k], b[k])
    elif isinstance(b, str):
        check(a == b, "Metadata changed")
    else:
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-8)


def score(verify):
    frozen, info, proto = [read(OUT/(s+".json")) for s in ("frozen", "model", "protocol")]
    check(frozen["model"] == digest(OUT/"model.json") and info["train"] == digest(OUT/"train.npz")
          and info["protocol"] == digest(OUT/"protocol.json")
          and proto["code"] == sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
          and proto["views"] == digest(R/"views/complete.json")
          and proto["repeat"] == digest(R/"repeat/complete.json"), "Inputs changed")
    with np.load(OUT/"train.npz") as z:
        check(z["x"].shape == (86, len(FIELDS)) and z["hist"].shape == (86, 2, 169), "Fit data")
        close(info["model"], fit_model(z["x"], z["hist"]))
    result = dict(frozen=digest(OUT/"frozen.json"), primary=proto["primary"], scope=proto["scope"],
                  bootstrap="Paired by location or image, reselect top k on each resample. "
                            "Fixed fit. Intervals pointwise, no multiplicity correction.",
                  random_control="uniform_cm is mIoU of expected confusion. random_mean and random_range95 "
                                 "use 10000 uniform subsets of size k on the original cohort.")
    methods = read(R/"heads/metrics.json")
    routes = {}
    for part in ("syn", "repeat", "dense"):
        path, paired = OUT/(part+"_plan.npz"), R/"heads"/(part+"_paired.npz")
        check(digest(path) == frozen["files"][part], "Plan changed")
        with np.load(path) as pl, np.load(paired) as z:
            ids = pl["ids"].tolist()
            routes[part] = pl["routes"].tolist()
            check(ids == z["ids"].tolist() and routes[part] == z["routes"].tolist()
                  and len(set(routes[part])) == len(ids) == N[part]
                  and not set(routes[part]).intersection(proto["fit_routes"]), "Location mismatch")
            rank, s = order(pl["x"], info["model"], ids)
            np.testing.assert_array_equal(rank, pl["order"])
            close(s, pl["scores"])
            arms = z["arms"].tolist()
            h = z["h"][:, [arms.index("base"), arms.index("center")]]
        scores = summarize(h, rank)
        for region in REGIONS:
            for arm, key in (("base", "base"), ("center", "all_center")):
                close(scores["25"]["regions"][region]["mIoU"][key], methods[part][region]["mIoU"][arm])
        result[part] = dict(n=len(ids), reference=digest(paired), budgets=scores)
        block = scores["25"]["regions"]["seam128"]
        print(part, "25% seam128", block["mIoU"], "random_mean", block["random_mean"],
              "iou_gain-entropy", block["delta_pp"]["iou_gain-entropy"], flush=True)
    check(routes["syn"] == routes["repeat"], "Repeat mismatch")
    if verify:
        close(read(OUT/"metrics.json"), result)
        print("PASS: R10 fit, ranking, quota, paired intervals and R9 endpoints")
    else:
        save(OUT/"metrics.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fit", "predict", "score", "verify"])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--r9", type=Path, default=R)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.stage in ("fit", "predict") and args.r9 != R:
        parser.error("fit and predict require the original R9 server layout")
    OUT, R = args.out.resolve(), args.r9.resolve()
    if args.stage == "fit":
        fit(args.workers)
    elif args.stage == "predict":
        predict(args.workers)
    else:
        score(args.stage == "verify")
