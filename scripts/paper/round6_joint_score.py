"""Paired, label-only evaluation of the frozen round-6 action heads."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from round6_joint import (ROOT, R5, SOURCE, SCORER, MODES, evidence, source_gt,
                          sha, read, save, actions)


def ground(profile):
    if profile == "source":
        return {r["image_id"]: r for r in read(SOURCE / "calibration_labels.json")["images"]
                if r["role"] == "validation"}
    if profile == "wild":
        path = ROOT / "configs/piers/paper20261109/datasets"
        dense = {r["canonical_pixel_sha256"] for r in read(path / "densepass_samples.json")["samples"]}
        return {r["image_id"]: r for r in read(path / "wildpass_samples.json")["samples"]
                if r["canonical_pixel_sha256"] not in dense}
    return {r["image_id"]: r for r in read(SCORER / "SCORER_ONLY_INDEX.json")["images"]}


def label(profile, r):
    if profile == "source":
        y = source_gt(r).copy()
        y[:, :512] = y[:, 1536:] = 255
        return y
    lut = np.full(256, 255, np.uint8)
    if profile == "wild":
        f = ROOT.parent / "data" / r["GT"]["path"]
        lut[[11,12,4,17,5,8]] = [0,1,12,11,12,12]
    else:
        f = Path(r["GT_path"])
        lut[:19] = read(SCORER / "SCORER_ONLY_INDEX.json")["map19_to13"]
    if sha(f) != r["GT_sha256"]:
        raise ValueError("GT hash mismatch")
    return lut[np.asarray(Image.open(f))]


def hist(y, a):
    return np.bincount(y.astype(int) * 13 + a, minlength=169).reshape(13, 13)


def miou(h):
    t = np.diagonal(h, axis1=-2, axis2=-1)
    u = h.sum(-1) + h.sum(-2) - t
    return 100 * np.divide(t, u, out=np.zeros_like(u, dtype=float), where=u > 0).mean(-1)


def collect(out, profile):
    folder = out / profile
    info = read(folder / "complete.json")
    labels = ground(profile)
    if set(info["ids"]) != labels.keys() or info["fit"] != sha(out / "protocol.json"):
        raise ValueError("Wrong profile")
    large = profile in {"dense", "sparse"}
    arrays = defaultdict(list)
    groups = []
    for key in info["ids"]:
        path = folder / (key + ".npz")
        if sha(path) != info["hashes"][key]:
            raise ValueError("Non-frozen decision")
        with np.load(path) as data:
            p = dict(data)
        d = evidence(profile, key)
        gt = label(profile, labels[key])
        groups.append(labels[key].get("source_original_id", key))
        flat, a = d["flat"], d["proposal"]
        b = d["base"].ravel()[flat]
        old = d["limited"].ravel()[flat] == a
        k = int(old.sum())
        y = gt.ravel()[flat]
        ok = y != 255
        correct, harm = y == a, y == b
        target = np.where(correct, 0, np.where(harm, 1, 2))
        arrays["valid"].append(int(ok.sum()))
        arrays["raw_budget"].append(k)
        if profile != "wild":
            valid = gt != 255
            before = hist(gt[valid], d["limited"][valid])
            unchanged = before - hist(y[ok], d["limited"].ravel()[flat][ok])
            if (unchanged < 0).any():
                raise ValueError("Inconsistent pool")
        if large:
            r3 = ROOT / "runs/round3" / profile / path.name
            if sha(r3) != read(r3.with_suffix(".json"))["output_sha256"]:
                raise ValueError("R3 identity mismatch")
            with np.load(r3) as f:
                if any(not np.array_equal(d[z], f[z]) for z in ["base", "limited", "flat", "proposal"]):
                    raise ValueError("R3 candidate drift")
                masks = np.unpackbits(f["bounded"], axis=2, count=2048).astype(bool)
            old_mask = masks.reshape(11, -1)[a, flat]
            masks.reshape(11, -1)[a, flat] = False
            masks &= valid[None]
            tp = np.bincount(gt[valid & (gt < 11) & masks[gt.clip(max=10), *np.indices(gt.shape)]],
                             minlength=11)
            pos = np.bincount(gt[valid & (gt < 11)], minlength=11)
            predicted = masks.sum((1, 2))
        with np.load(R5 / profile / "decisions" / path.name) as f:
            r5 = f["rerank"]
            if not np.array_equal(np.where(r5, a, b), f["rerank_prediction"].ravel()[flat]):
                raise ValueError("Prior decision mismatch")
        for m in (*MODES, "uncoupled", "r3", "r5"):
            if m in ("r3", "r5"):
                edit = old if m == "r3" else r5
                mask = old_mask if m == "r3" and large else None
            else:
                post = p["bilinear" if m == "uncoupled" else m]
                edit, mask = p[m + "_edit"], p[m + "_mask"]
                e, t = actions(post, k, float(m != "uncoupled"))
                if not np.array_equal(e, edit) or not np.array_equal(t, mask) or np.any(edit & ~mask):
                    raise ValueError("Joint policy mismatch")
                nll = -np.log(np.maximum(post[ok, target[ok]], 1e-12)).sum(dtype=float)
                arrays["loss_" + m].append(nll)
                arrays["text_errors_" + m].append(int(((mask != correct) & ok).sum()))
            if int(edit.sum()) != k:
                raise ValueError("Unmatched raw edit budget")
            good, bad = int((edit & correct).sum()), int((edit & harm).sum())
            arrays["counts_" + m].append([int((edit & ok).sum()), good, bad, good - bad])
            if profile != "wild":
                h = unchanged + hist(y[ok], np.where(edit, a, b)[ok])
                if m == "r3" and not np.array_equal(h, before):
                    raise ValueError("Histogram replay failed")
                arrays["hist_" + m].append(h)
            if large and mask is not None:
                hit = tp + np.bincount(a[correct & mask], minlength=11)
                union = predicted + np.bincount(a[ok & mask], minlength=11) + pos - hit
                arrays["text_" + m].append(np.stack([hit, union]))
    return info["ids"], groups, {k: np.asarray(v) for k, v in arrays.items()}


def report(out, profile):
    ids, groups, a = collect(out, profile)
    keys, inv = np.unique(groups, return_inverse=True)
    n = len(keys)
    draws = np.random.default_rng(1234).multinomial(n, np.full(n, 1/n), 10000)
    w = np.vstack([np.ones(n), draws])[:, inv]
    def total(k):
        return (w @ a[k].reshape(len(ids), -1)).reshape((len(w), *a[k].shape[1:]))
    result = dict(images=len(ids), groups=n, raw_budget=int(a["raw_budget"].sum()),
                  valid_candidates=int(a["valid"].sum()), bootstrap=10000, code=sha(Path(__file__)),
                  methods={}, contrasts={})
    dist = {}
    for m in (*MODES, "uncoupled", "r3", "r5"):
        z = dict(zip(("valid_edits","corrected","harmed","net"), total("counts_" + m).T))
        if "hist_" + m in a:
            z["mIoU"] = miou(total("hist_" + m))
        if "text_" + m in a:
            h = total("text_" + m)
            z["mask11"] = 100 * (h[:, 0] / np.maximum(h[:, 1], 1)).mean(1)
        if "loss_" + m in a:
            z["nll"] = total("loss_" + m) / total("valid")
            z["text_errors"] = total("text_errors_" + m)
            z["joint_net"] = z["net"] - z["text_errors"]
        dist[m] = z
        result["methods"][m] = {k: float(v[0]) for k,v in z.items()}
    for b in ("semantic", "text", "mlp", "add", "uncoupled", "r3", "r5"):
        r = {}
        for k in sorted(set(dist["bilinear"]) & set(dist[b])):
            diff = dist["bilinear"][k] - dist[b][k]
            r[k] = [float(diff[0]), *np.quantile(diff[1:], [.025, .975]).tolist()]
        result["contrasts"]["bilinear-" + b] = r
    print(profile, result["methods"]["bilinear"], result["contrasts"]["bilinear-r3"], flush=True)
    dst = out / profile / "score"
    dst.mkdir()
    np.savez_compressed(dst / "per_image.npz", ids=ids, groups=groups, **a)
    save(dst / "metrics.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=["dense", "sparse", "wild", "source"])
    parser.add_argument("--out", type=Path, default=ROOT / "runs/round6/joint")
    args = parser.parse_args()
    report(args.out, args.profile)
