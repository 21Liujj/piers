"""Exploratory diagnosis of transfer failure. No changes to the frozen R3 or R6 runs.

The calibration study uses DensePASS labels for training. It must never be
included in a zero-shot table. The EM arm uses only unlabeled target proposals.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, log_softmax

from round6_joint import ROOT, R5, SEEDS, evidence, read, save, sha, actions
from round6_joint_score import ground, label, hist, miou

R6 = ROOT / "runs/round6/joint"
OUT = ROOT / "runs/round7/adapt"
PROFILES = ("dense", "sparse", "wild")
HEADS = {"rank": [0], "joint": list(range(1, 7)), "combined": list(range(7))}


def pack(profile, key, meta):
    path = R6 / profile / (key + ".npz")
    if sha(path) != meta["hashes"][key]:
        raise ValueError("Changed R6 prediction")
    d = evidence(profile, key)
    cols = [d["rank"][:, None]]
    with np.load(path) as f:
        for m in ("semantic", "text", "bilinear"):
            s = np.log(np.maximum(f[m], 1e-6))
            cols.append(s[:, :2] - s[:, 2:])
        return d, np.column_stack(cols).astype(float), f["bilinear"].astype(float)


def fit(x, y, weights):
    # Weighted multinomial calibration, two log odds against the third outcome.
    w = weights / weights.sum()
    mu = w @ x
    scale = np.sqrt(w @ ((x - mu)**2)).clip(.001)
    u = np.column_stack([np.ones(len(x)), (x - mu) / scale])
    def loss(v):
        b = v.reshape(-1, 2)
        logp = log_softmax(np.column_stack([u @ b, np.zeros(len(x))]), axis=1)
        v = -w @ logp[np.arange(len(x)), y] + .0005 * np.square(b[1:]).sum()
        r = np.exp(logp)
        r[np.arange(len(x)), y] -= 1
        grad = u.T @ (r[:, :2] * w[:, None])
        grad[1:] += .001 * b[1:]
        return v, grad.ravel()
    result = minimize(loss, np.zeros(2 * u.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ValueError(result.message)
    return dict(mu=mu.tolist(), scale=scale.tolist(), coef=result.x.reshape(-1, 2).tolist())


def calibrate(x, model):
    u = np.column_stack([np.ones(len(x)), (x - model["mu"]) / model["scale"]])
    return softmax(np.column_stack([u @ model["coef"], np.zeros(len(x))]), axis=1)


def train():
    OUT.mkdir(parents=True, exist_ok=False)
    meta = read(R6 / "dense/complete.json")
    truth = ground("dense")
    keys = sorted(meta["ids"], key=lambda k: hashlib.sha256(("r7/" + k).encode()).hexdigest())
    folds = {k: i % 5 for i,k in enumerate(keys)}
    blocks = []
    for i,key in enumerate(keys):
        d,x,_ = pack("dense", key, meta)
        y = label("dense", truth[key]).ravel()[d["flat"]]
        target = np.where(y == d["proposal"], 0, np.where(y == d["base"].ravel()[d["flat"]], 1, 2))
        pool = np.flatnonzero(y != 255)
        if len(pool):
            ix = np.random.default_rng(1234 + i).choice(pool, min(2048, len(pool)), replace=False)
            blocks.append((x[ix], target[ix], np.full(len(ix),len(pool)/len(ix)), np.full(len(ix),folds[key])))
    x,y,w,f = (np.concatenate(v) for v in zip(*blocks))
    for omit in range(-1, 5):
        include = f != omit
        params = {m:fit(x[include][:,sel], y[include], w[include]) for m,sel in HEADS.items()}
        save(OUT / f"model{omit}.json", dict(params=params, train=[k for k in keys if folds[k] != omit]))
        print("held-out fold", omit, "samples", int(include.sum()), flush=True)
    save(OUT / "protocol.json", dict(folds=folds, heads=HEADS, code=sha(Path(__file__)),
        scope="DensePASS supervised image cross-fitting, external WildPASS partial labels. "
              "EM is transductive. No claim of a blind test.", raw_budget="R3",
        fit=sha(R6 / "protocol.json"), models={str(i):sha(OUT / f"model{i}.json") for i in range(-1, 5)}))


def em_prior(sample, source):
    """ML label-shift fixed point. Validity depends on calibrated posteriors and stable p(x|y)."""
    ratio = sample / source
    prior = source.copy()
    for _ in range(100):
        z = ratio * prior
        new = (z / z.sum(1, keepdims=True)).mean(0)
        if np.abs(new - prior).max() < 1e-7:
            return new
        prior = new
    return prior


def predict(profile):
    # This stage opens no GT. Predictions from a supervised fit stay in a separate directory.
    dst = OUT / profile
    dst.mkdir()
    cfg = read(OUT / "protocol.json")
    meta = read(R6 / profile / "complete.json")
    if profile == "wild":
        used = {r["canonical_pixel_sha256"] for r in
                read(ROOT / "configs/piers/paper20261109/datasets/densepass_samples.json")["samples"]}
        rows = read(R5 / "wild/inputs.json")
        if {r["image_id"] for r in rows} != set(meta["ids"]) or any(r["pixels"] in used for r in rows):
            raise ValueError("Duplicate training image in external test")
    models = {}
    for key, digest in cfg["models"].items():
        path = OUT / f"model{key}.json"
        if sha(path) != digest:
            raise ValueError("Model changed")
        models[int(key)] = read(path)
    counts = np.array(read(R6 / "protocol.json")["counts"]["fit"], dtype=float)
    source = counts/counts.sum()
    parts = []
    rng = np.random.default_rng(1234)
    for key in meta["ids"]:
        path = R6 / profile / (key + ".npz")
        if sha(path) != meta["hashes"][key]:
            raise ValueError("Wrong input for EM")
        with np.load(path) as f:
            block = f["bilinear"]
            parts.append(block[rng.random(len(block)) < .04])
    prior = em_prior(np.concatenate(parts).astype(float), source)
    hashes = {}
    for key in meta["ids"]:
        d,x,p = pack(profile, key, meta)
        model = models[-1 if profile == "wild" else cfg["folds"][key]]
        if key in model["train"]:
            raise ValueError("Image used to fit its own calibrator")
        k = int((d["limited"].ravel()[d["flat"]] == d["proposal"]).sum())
        q = p * (prior / source)
        post = {"em": q / q.sum(1, keepdims=True)}
        post.update({m:calibrate(x[:,idx], model["params"][m]) for m,idx in HEADS.items()})
        result = {}
        for arm, prob in post.items():
            result[arm] = prob.astype(np.float32)
            result[arm+"_edit"], result[arm+"_mask"] = actions(result[arm], k)
        path = dst / (key + ".npz")
        np.savez_compressed(path, **result)
        hashes[key] = sha(path)
    save(dst / "frozen.json", dict(ids=meta["ids"], hashes=hashes, source=source.tolist(),
                                   em=prior.tolist(), code=sha(Path(__file__))))


def score(profile):
    folder = OUT / profile
    info = read(folder / "frozen.json")
    truth = ground(profile)
    if set(info["ids"]) != truth.keys():
        raise ValueError("Wrong samples")
    names = ("r3", "bilinear", "em", *HEADS)
    rows = {name:[] for name in names}
    hists = {name:[] for name in names}
    for key in info["ids"]:
        file = folder / (key + ".npz")
        if sha(file) != info["hashes"][key]:
            raise ValueError("Changed predictions")
        with np.load(file) as f, np.load(R6 / profile / file.name) as r:
            p = dict(f)
            for col in ("bilinear","bilinear_edit","bilinear_mask"):
                p[col] = r[col]
        d = evidence(profile, key)
        flat,a = d["flat"],d["proposal"]
        prior = d["limited"].ravel()[flat] == a
        gt = label(profile,truth[key])
        y,b = gt.ravel()[flat], d["base"].ravel()[flat]
        valid = y != 255
        target = np.where(y == a, 0, np.where(y == b, 1, 2))
        if profile != "wild":
            unchanged = gt != 255
            unchanged.ravel()[flat] = False
            fixed = hist(gt[unchanged],d["limited"][unchanged])
        for name in names:
            mask_errors = nll = 0.
            if name == "r3":
                edit = prior
            else:
                edit, mask = p[name+"_edit"], p[name+"_mask"]
                if np.any(edit & ~mask) or edit.sum() != prior.sum():
                    raise ValueError("Broken budget")
                mask_errors = int(((mask != (y == a)) & valid).sum())
                nll = -np.log(np.maximum(p[name][valid, target[valid]],1e-12)).sum(dtype=float)
            c, h = int((edit & (y == a)).sum()), int((edit & (y == b)).sum())
            rows[name].append([valid.sum(), (valid & edit).sum(), c, h, c-h, mask_errors, nll])
            if profile != "wild":
                hists[name].append(fixed + hist(y[valid], np.where(edit,a,b)[valid]))
    n = len(info["ids"])
    w = np.vstack([np.ones(n), np.random.default_rng(1234).multinomial(n, np.full(n,1/n),10000)])
    dist = {}
    for m in names:
        total, valid, good, bad, net, err, loss = (w @ np.array(rows[m])).T
        z = dict(valid_edits=valid, corrected=good, harmed=bad, net=net)
        if m != "r3":
            z.update(text_error_pct=100*err/total, nll=loss/total, joint_net=net-err)
        if profile != "wild":
            z["mIoU"] = miou((w @ np.array(hists[m]).reshape(n,-1)).reshape(-1,13,13))
        dist[m] = z
    summary = {m:{k:float(v[0]) for k,v in z.items()} for m,z in dist.items()}
    contrasts = {}
    for m,b in (("em","bilinear"),("combined","bilinear"),("combined","r3"),
                ("combined","rank"),("combined","joint"),("em","r3")):
        block = {}
        for k in sorted(dist[m].keys() & dist[b].keys()):
            v = dist[m][k] - dist[b][k]
            block[k] = [float(v[0]), *np.quantile(v[1:], [.025,.975]).tolist()]
        contrasts[m+"-"+b] = block
    np.savez_compressed(folder / "per_image.npz", ids=info["ids"], **rows,
                        **{"hist_"+m:v for m,v in hists.items() if v})
    save(folder / "metrics.json", dict(profile=profile, methods=summary, contrasts=contrasts,
         bootstrap="10000 paired image resamples conditional on fits. No fold refitting.",
         columns=["valid_candidates","valid_edits","corrected","harmed","net",
                  "candidate_text_errors","nll_sum"], r3="text errors and loss unavailable"))
    print(profile, contrasts["combined-r3"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["train","predict","score"])
    p.add_argument("--profile", choices=PROFILES)
    args = p.parse_args()
    if args.stage == "train":
        train()
    elif args.stage == "predict":
        predict(args.profile)
    else:
        score(args.profile)
