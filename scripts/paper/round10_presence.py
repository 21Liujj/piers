"""Selective DensePASS queries under an empirically calibrated false-alarm cap.

python scripts/paper/round10_presence.py run
python scripts/paper/round10_presence.py verify

The output for a retained query is always R9 projection_limited. For class
presence p and expected recall r conditional on presence, the expected gain
over abstention is p*r. The alarm cost for an absent class is bounded by
(1-p) if the predicted area is >=16, and is zero otherwise. The Lagrangian
rule ranks by logit(p)+log(r). Thresholds use actual valid-pixel alarm counts
on a separate calibration fold. There is no out-of-sample FPR guarantee.
"""
import argparse
import hashlib
import io
import os
from pathlib import Path
import tarfile

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import round9_i1 as r9
from round10_risk import check, folds, reference

SRC = r9.ROOT / "results/round9/i1"
OUT = r9.ROOT / "results/round10/presence"
ARCHIVE = r9.ROOT.parent / "PIERS_20261227_R9_predictions.tar.gz"
BUDGETS = (30, 20)
ARMS = ("area", "semantic", "joint", "presence_only")
PAIRS = (("joint", "semantic"), ("joint", "area"), ("joint", "presence_only"),
         ("semantic", "area"))
SEM = ["log_area", "log_nonempty_rows", "vertical_center", "vertical_spread",
       "max_50x64_share", "log_nonempty_50x64"] + ["class%d" % i for i in range(11)]
TEXT = ["log_text_area", "log_intersection", "text_present", "agreement_present",
        "text_fraction", "semantic_fraction", "dice", "log_area_interaction"]
RIDGE = 4.0


def features(blob):
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        sem, text = z["projection_limited"], z["prior"]
        check(sem.shape == text.shape == (11, 400, 256) and
              np.array_equal(sem & text, z["intersection"]), "R9 masks changed")
    lut = np.array([x.bit_count() for x in range(256)], np.uint8)
    counts = lut[sem]
    row = counts.sum(2, dtype=np.int64)
    area = row.sum(1)
    denom = area.clip(1)
    blocks = counts.reshape(11, 8, 50, 32, 8).sum((2, 4)).reshape(11, -1)
    y = (np.arange(400)+.5)/400
    center = row @ y / denom
    spread = np.sqrt((row @ (y*y) / denom-center**2).clip(0))
    mask = np.column_stack([np.log1p(area), np.log1p((row > 0).sum(1)), center, spread,
                            blocks.max(1)/denom, np.log1p((blocks > 0).sum(1)), np.eye(11)])
    b, c = [lut[x].sum((1, 2), dtype=np.int64) for x in (text, sem & text)]
    joint = np.column_stack([np.log1p(b), np.log1p(c), b > 0, c > 0, c/b.clip(1),
                             c/denom, 2*c/(area+b).clip(1), np.log1p(b)*np.log1p(area)])
    return np.column_stack([mask, joint]), area


def extract(archive, ids):
    frozen = r9.read(SRC / "frozen.json")
    paths = {"i1/"+p+"/"+r["key"]+".npz": r["sha"]
             for p in r9.PROFILES for r in frozen["records"][p]}
    data = {}
    with tarfile.open(archive, mode="r|gz") as stream:
        for member in stream:
            if member.name not in paths:
                continue
            check(member.isfile() and member.name not in data, "Invalid file in R9 archive")
            payload = stream.extractfile(member).read()
            check(hashlib.sha256(payload).hexdigest() == paths[member.name], "R9 mask SHA")
            data[member.name] = features(payload)
    check(len(data) == len(paths) == 200, "Expected 200 R9 outputs")
    return {p: tuple(map(np.stack, zip(*(data["i1/"+p+"/"+k+".npz"] for k in ids))))
            for p in r9.PROFILES}


def sigmoid(z):
    return np.exp(-np.logaddexp(0., -z))


def fit(x, y):
    """Ridge logistic or fractional logistic. Newton steps with backtracking."""
    theta = np.zeros(x.shape[1])
    reg = np.diag([0.] + [RIDGE]*(len(theta)-1))

    def objective(v):
        z = x @ v
        return (np.logaddexp(0., z)-y*z).sum() + .5*v @ reg @ v

    for _ in range(50):
        p = sigmoid(x @ theta)
        g = x.T @ (p-y) + reg @ theta
        if np.max(np.abs(g)) < 1e-6:
            return theta
        h = x.T @ ((p*(1-p))[:, None]*x) + reg
        step = np.linalg.solve(h, g)
        for _ in range(30):
            if objective(theta-step) <= objective(theta)-.0001*g @ step:
                break
            step *= .5
        theta -= step
    raise RuntimeError("Newton iteration did not converge")


def predict(x, train, fit_counts):
    # Standardization and both objectives use the 60 fit images only.
    xf = x[train].reshape(-1, x.shape[-1])
    mean, std = xf.mean(0), xf.std(0).clip(.001)
    x = np.concatenate([np.ones((*x.shape[:2], 1)), (x-mean)/std], axis=2)
    z = x[train].reshape(-1, x.shape[-1])
    t, _, n = fit_counts.transpose(1, 0, 2).reshape(3, -1)
    present = t+n > 0
    b = fit(z, present.astype(float))
    c = fit(z[present], t[present]/(t+n)[present])
    logit, recall = x @ b, x @ c
    return logit, logit-np.logaddexp(0., -recall), sigmoid(recall), np.r_[mean, std, b, c]


def threshold(s, counts, budget):
    t, f, n = counts.transpose(1, 0, 2)
    neg = t+n == 0
    bad = np.sort(s[neg & (f >= 16)])[::-1]
    limit = int(neg.sum())*budget//100
    cut = bad[limit] if len(bad) > limit else -1e30
    check((bad > cut).sum() <= limit, "Calibration cap")
    return [cut, int(neg.sum()), int((bad > cut).sum())]


def crossfit(x, area, h, fold):
    check(x.shape == (100, 11, len(SEM+TEXT)) and np.isfinite(x).all(), "Feature shape")
    check(np.all(h[:, 0]+h[:, 1] <= area), "Invalid prediction area")
    keep = np.zeros((100, len(BUDGETS), len(ARMS), 11), bool)
    pred = np.zeros((100, 2, 2, 11))
    cal = np.zeros((5, len(BUDGETS), len(ARMS), 3))
    model = []
    for k in range(5):
        test, tune = fold == k, fold == (k+1) % 5
        train = ~(test | tune)
        check([train.sum(), tune.sum(), test.sum()] == [60, 20, 20], "Bad fold")
        ls, gs, rs, ws = predict(x[:, :, :len(SEM)], train, h[train])
        lj, gj, rj, wj = predict(x, train, h[train])
        pred[test] = np.stack([sigmoid(ls), rs, sigmoid(lj), rj], axis=1)[test].reshape(20, 2, 2, 11)
        model.append(np.r_[ws, wj])
        for j, s in enumerate((area.astype(float), gs, gj, lj)):
            # Quantize rankings only to stabilize numerical ties across BLAS builds.
            s = s.round(7)
            for i, budget in enumerate(BUDGETS):
                cal[k, i, j] = threshold(s[tune], h[tune], budget)
                keep[test, i, j] = (area[test] < 16) | (s[test] > cal[k, i, j, 0])
    return dict(keep=keep, predictions=pred, calibration=cal, models=np.stack(model))


def summarize(h, fitted):
    w = np.vstack([np.ones(100), np.random.default_rng(1234).multinomial(100, np.full(100, .01), 10000)])
    pos = h[:, 0]+h[:, 2] > 0
    recall = h[:, 0]/(h[:, 0]+h[:, 2]).clip(1)
    result = {"diagnostics": {}}
    for j, name in enumerate(("semantic", "joint")):
        p, r = fitted["predictions"][:, j].transpose(1, 0, 2)
        result["diagnostics"][name] = dict(presence_brier=float(np.mean((p-pos)**2)),
            positive_recall_mae=float(np.mean(np.abs(recall[pos]-r[pos]))))
    for b, budget in enumerate(BUDGETS):
        arms, dist, delta = {}, {}, {}
        for i, name in enumerate(ARMS):
            accept = fitted["keep"][:, b, i]
            a = h.copy()
            a[:, 2] += a[:, 0]*~accept
            a[:, :2] *= accept[:, None]
            d, extra = r9.metrics(a, w, True)
            arms[name] = {**{m: float(v[0]) for m, v in d.items()}, **extra}
            dist[name] = d
        for a, c in PAIRS:
            diff = {}
            for metric in ("positive_recall", "positive_iou", "negative_fpr", "mask11", "recall", "precision"):
                d = dist[a][metric]-dist[c][metric]
                diff[metric] = [float(d[0]), *np.quantile(d[1:], [.025, .975]).tolist()]
            delta[a+"-"+c] = diff
        result[str(budget)] = dict(arms=arms, delta=delta)
    return result


def compare(a, b):
    if isinstance(a, dict):
        check(a.keys() == b.keys(), "Report keys")
        for key in a:
            compare(a[key], b[key])
    else:
        np.testing.assert_allclose(a, b, rtol=0, atol=2e-7)


def main(out, archive, run):
    ids = r9.read(SRC / "protocol.json")["ids"]
    fold = folds(ids)
    spec = dict(ids=ids, folds=fold.tolist(), budgets=list(BUDGETS), arms=list(ARMS), ridge=RIDGE,
        code=r9.sha(Path(__file__)), reference=r9.sha(SRC / "frozen.json"),
        primary="Sparse, 30% calibration target, joint minus semantic positive-query mean recall. "
                "Report realized FPR together. Fixed final semantic projection in every arm.",
        secondary="20% calibration target, area and presence-only controls, dense matched replay.",
        split="Test fold k, calibration (k+1) mod 5, other 3 folds for model training.",
        score="Area, semantic logit(p)+log(r), joint logit(p)+log(r), joint logit(p). "
              "Keep if score > threshold. Always retain raw areas below 16 (zero alarm risk).",
        predictors=dict(semantic=SEM, additional_joint=TEXT),
        model="Semantic then joint, each concatenates means, stds, presence and conditional recall "
              "coefficients (intercept first). Fractional log-loss for conditional recall.",
        calibration_columns=["threshold", "negative_queries", "retained_alarms"],
        intervals="Paired image bootstrap 10000 draws seed 1234, fixed fitted decisions, 95% percentile.",
        scope="Supervised DensePASS development set, not a guarantee on future FPR. "
              "The final projection already uses text upstream. Only ranking inputs differ.")
    if run:
        out.mkdir(exist_ok=False, parents=True)
        r9.save(out / "protocol.json", spec)
        data = extract(archive, ids)
    else:
        check(spec == r9.read(out / "protocol.json"), "Protocol changed")
        old = r9.read(out / "metrics.json")
    report = dict(protocol=r9.sha(out / "protocol.json"), profiles={}, hashes={})
    for p in r9.PROFILES:
        file = out / (p + ".npz")
        h = reference(SRC, p, ids)[:, 1]
        if run:
            x, area = data[p]
        else:
            check(r9.sha(file) == old["hashes"][p], "Count file changed")
            with np.load(file, allow_pickle=False) as z:
                x, area = z["x"], z["area"]
                check(z["ids"].tolist() == ids and np.array_equal(z["h"], h), "R9 mismatch")
        fitted = crossfit(x, area, h, fold)
        if run:
            np.savez_compressed(file, ids=ids, x=x, area=area, h=h, **fitted)
        else:
            with np.load(file, allow_pickle=False) as z:
                for key, arr in fitted.items():
                    compare(arr, z[key])
        report["hashes"][p] = r9.sha(file)
        block = report["profiles"][p] = summarize(h, fitted)
        print(p, block["diagnostics"])
        for b in ("30", "20"):
            print(b, {a: [round(d[m], 4) for m in ("negative_fpr", "positive_recall", "positive_iou", "mask11")]
                      for a, d in block[b]["arms"].items()})
            print("joint-semantic", block[b]["delta"]["joint-semantic"], flush=True)
    if run:
        r9.save(out / "metrics.json", report)
    else:
        check(old["protocol"] == report["protocol"], "Metadata mismatch")
        compare(report["profiles"], old["profiles"])
        print("PASS: models, gates, counts and paired intervals verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["run", "verify"])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    main(args.out, args.archive, args.stage == "run")
