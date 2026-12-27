"""NumPy-only audit of the archived R9 I1 statistics. No GT or network required.

python scripts/paper/round9_i1_verify.py results/round9
Use --training-free to check just the first experiment.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def require(condition, why):
    if not condition:
        raise ValueError(why)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def checked(path, digest, source=False):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() == digest:
        return
    if source and hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() == digest:
        return
    raise ValueError(f"Changed file {path}")


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-7)


def recompute(a, weights, full):
    """Independent replay from image-level counts in the archive."""
    def pct(x, y):
        return 100. * np.divide(x, y, out=np.zeros_like(x, dtype=float), where=(y != 0))
    t, f, n = (weights @ a.reshape(100, 33)).reshape(-1, 3, 11).transpose(1, 0, 2)
    iou = pct(t, t+f+n)
    hit, extra, miss = t.sum(1), f.sum(1), n.sum(1)
    metrics = dict(mask11=iou.mean(1), precision=pct(hit, hit+extra), recall=pct(hit, hit+miss),
                   tp=hit, fp=extra, fn=miss)
    if full:
        t, f, n = a.transpose(1, 0, 2)
        yes = (t+n) > 0
        no = ~yes
        def total(z):
            return weights @ z.sum(1)
        metrics.update(negative_fpr=pct(total(no & (f >= 16)), total(no)),
                       negative_any=pct(total(no & (f > 0)), total(no)),
                       negative_pixels=total(no*f),
                       positive_iou=pct(total(pct(t, t+f+n)), 100*total(yes)),
                       positive_recall=pct(total(pct(t, t+n)), 100*total(yes)),
                       near_empty_rate=pct(total(yes & (t+f < 16)), total(yes)))
    return metrics, iou[0]


def verify_scores(directory, profile, expected_ids, weights):
    scores = directory / profile / "score"
    report = load(scores / "metrics.json")
    checked(directory / "frozen.json", report["frozen"])
    checked(scores / "per_image.npz", report["counts"])
    with np.load(scores / "per_image.npz", allow_pickle=False) as z:
        a = z["tp_fp_fn"]
        size, names = z["valid_pixels"], z["arms"].tolist()
        require(z["ids"].tolist() == expected_ids, "Unexpected image list")
        require(z["strata"].tolist() == ["all", "none", "single", "multi"], "Wrong strata")
        require(len(set(names)) == len(names), "Repeated experiment arm")
        if directory.name == "i1_fit":
            group = load(directory / "protocol.json")["folds"]
            close(z["folds"], [group[k] for k in expected_ids])
    require(a.shape == (100, len(names), 4, 3, 11), "Bad dimensions")
    require((a >= 0).all(), "Negative counts")
    close(a[:, :, 0], a[:, :, 1:].sum(axis=2))
    close(size[:, 0], size[:, 1:].sum(axis=1))
    positives = a[:, :, :, 0] + a[:, :, :, 2]
    require((positives == positives[:, :1]).all(), "Mismatched GT populations")
    for i, region in enumerate(("all", "none", "single", "multi")):
        section = report["strata"][region]
        close(size[:, i].sum(), section["valid_pixels"])
        distributions = {}
        for j, name in enumerate(names):
            d, iou = recompute(a[:, j, i], weights, i == 0)
            distributions[name] = d
            arm = section["arms"][name]
            close(iou, arm["iou"])
            close(a[:, j, i].sum(axis=0), arm["tp_fp_fn"])
            for metric, samples in d.items():
                close(samples[0], arm[metric])
            if i == 0:
                t, f, n = a[:, j, 0].transpose(1, 0, 2)
                negative = (t+n) == 0
                false = negative & (f >= 16)
                close(negative.sum(), arm["negative"])
                close((~negative).sum(), arm["positive"])
                close(negative.sum(axis=0), arm["negative_by_class"])
                close(false.sum(axis=0), arm["fp16_by_class"])
                close(false.sum(), arm["negative_fp16"])
                close(((~negative) & (t+f < 16)).sum(), arm["near_empty"])
        target = "repair" if directory.name == "i1" else "joint_support"
        for name in names:
            if name != target:
                require(target+"-"+name in section["contrasts"], "Missing paired contrast")
        for contrast, archived in section["contrasts"].items():
            first, second = contrast.split("-")
            for metric, samples in distributions[first].items():
                diff = samples - distributions[second][metric]
                close([diff[0], *np.percentile(diff[1:], [2.5, 97.5])], archived[metric])
            close(np.subtract(section["arms"][first]["iou"], section["arms"][second]["iou"]),
                  archived["iou_delta"])
    print(directory.name, profile, target, round(report["strata"]["all"]["arms"][target]["mask11"], 5))
    return dict(zip(names, a.transpose(1, 0, 2, 3, 4)))


def verify(root, history, training_free):
    base, fit = root / "i1", root / "i1_fit"
    cfg = load(base / "protocol.json")
    frozen = load(base / "frozen.json")
    checked(base / "protocol.json", frozen["protocol"])
    checked(Path(__file__).with_name("round9_i1.py"), cfg["code"], source=True)
    ids = cfg["ids"]
    require(len(ids) == len(set(ids)) == 100, "100 distinct image IDs required")
    draws = np.random.default_rng(1234).multinomial(100, np.full(100, .01), 10000)
    weights = np.vstack([np.ones(100), draws])
    if not training_free:
        fitted = load(fit / "protocol.json")
        models = load(fit / "models.json")
        sealed = load(fit / "frozen.json")
        checked(fit / "protocol.json", models["protocol"])
        checked(fit / "models.json", sealed["models"])
        checked(base / "frozen.json", fitted["reference"])
        checked(Path(__file__).with_name("round9_i1_fit.py"), fitted["code"], source=True)
        require(fitted["ids"] == ids and len(set(fitted["images"].values())) == 100,
                "Supervised image universe mismatch")
        order = sorted(ids, key=lambda k: hashlib.sha256(("r7/" + k).encode()).hexdigest())
        fold = {k: j % 5 for j, k in enumerate(order)}
        require(fold == fitted["folds"], "Fold assignment changed")
        for f in range(5):
            info = models["folds"][str(f)]
            require(info["train"] == [k for k in ids if fold[k] != f], "Unexpected training image")
            require(info["holdout"] == [k for k in ids if fold[k] == f], "Unexpected holdout")
            if (fit / f"fold{f}.pt").exists():
                checked(fit / f"fold{f}.pt", info["sha"])
    for p in ("sparse", "dense"):
        require([r["key"] for r in frozen["records"][p]] == ids, "R9 image mismatch")
        controls = verify_scores(base, p, ids, weights)
        with np.load(history / p / "per_image.npz") as z:
            lookup = {k: j for j, k in enumerate(z["ids"].tolist())}
            for arm in ("prior", "consistency", "intersection"):
                close(controls[arm][:, 0], z["tp_fp_fn"][[lookup[k] for k in ids],
                                                         z["arms"].tolist().index(arm)])
        if not training_free:
            require({k: v["fold"] for k, v in sealed["records"][p].items()} == fold,
                    "Prediction used an incorrect fold")
            result = verify_scores(fit, p, ids, weights)
            for arm in controls:
                close(result[arm], controls[arm])
    print("Archived I1 counts, regions, R8 controls and paired intervals agree.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT / "results/round9")
    parser.add_argument("--history", type=Path,
                        default=ROOT / "results/thesis_20261227/round8/masks")
    parser.add_argument("--training-free", action="store_true")
    opt = parser.parse_args()
    verify(opt.root, opt.history, opt.training_free)
