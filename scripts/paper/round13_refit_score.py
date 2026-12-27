"""Paired sensitivity of indoor factorial effects to per-arm head calibration."""
import argparse
from pathlib import Path

from round9_verify import arrays, interval, np
from round10_ring_score import compare
from round13_factor import ROOT, ARMS, METHODS, digest, read, require, save
import round13_factor_score as factor
from round13_refit import audit
from round13_transfer_score import LABELS, CLASSES


def controls(root, protocol, z):
    """Match every image, region and confusion cell before computing any effects."""
    out, old, _ = factor.audit(root)
    fixed = arrays(out / "paired.npz")
    previous = read(out / "metrics.json")
    refs, _ = factor.validate(out, z, protocol["rows"])
    refs["factor"] = digest(out / "paired.npz")
    require(previous["references"] == {k: refs[k] for k in ("indoor", "transfer")}
            and previous["paired"] == refs["factor"]
            and previous["code"] == digest(Path(factor.__file__))
            and previous["frozen"] == protocol["factor"] == digest(out / "frozen.json")
            and previous["seed"] == protocol["seed"] == 1234
            and previous["bootstrap"] == protocol["bootstrap"] == 10000
            and protocol["rows"] == old["rows"] and protocol["arms"] == ARMS
            and protocol["methods"] == METHODS, "Fixed-head reference or protocol changed")
    refs["factor_metrics"] = digest(out / "metrics.json")
    for key in ("ids", "groups", "arms", "methods", "regions", "classes", "gt_sha"):
        require(np.array_equal(z[key], fixed[key]), "Unpaired " + key)
    h, f = z["hist"], fixed["hist"]
    require(h.shape == f.shape and np.array_equal(h.sum(-1), f.sum(-1)),
            "Changed valid support by image, arm, method, region or class")
    require(np.array_equal(h[:, :, 0], f[:, :, 0]), "Raw confusion drift in one or more arms")
    require(np.array_equal(h[:, 3], f[:, 3]), "C4 indexed confusion drift")
    return f, previous, refs


def draws(h, w):
    """Keep all resampled mIoUs for paired changes in effects and cell values."""
    tp = np.diagonal(h, axis1=-2, axis2=-1)
    union = h.sum(-1) + h.sum(-2) - tp
    pooled = w @ np.stack([tp, union], axis=2).reshape(len(h), -1)
    t, u = pooled.reshape(len(w), len(ARMS), 2, len(CLASSES)).transpose(2, 0, 1, 3)
    return (100 * t / u.clip(1)).mean(2)


def paired(x):
    return {name: interval(col) for name, col in zip(ARMS, x.T)}


def summarize(z, fixed, previous):
    rooms, w = factor.sampling(z["groups"])
    h = z["hist"]
    require(rooms == 68 and w.shape == (10001, 373), "Room bootstrap changed")
    report = dict(images=len(h), rooms=rooms)
    for i, region in enumerate(factor.REGIONS):
        g = h[:, 0, 0, i].sum((0, 2))
        block = dict(valid_pixels=int(g.sum()), support=dict(zip(CLASSES, g.tolist())))
        raw = draws(h[:, :, 0, i], w)
        for j, method in enumerate(METHODS):
            a = draws(h[:, :, j, i], w)
            b = draws(fixed[:, :, j, i], w)
            current = factor.quality(h[:, :, j, i], w)
            old = previous[region][method]
            for sample, target in ((a, current), (b, old)):
                require(compare(factor.values(sample), target["mIoU"])
                        and compare(factor.effects(sample), target["delta_pp"]),
                        "Pooled mIoU or paired effects changed for " + region + "/" + method)
            # Differences are taken *within* each room resample, including
            # differences of differences. Interval endpoints never get subtracted.
            current.update(fixed_mIoU=old["mIoU"], fixed_delta_pp=old["delta_pp"],
                           refit_minus_fixed_pp=paired(a - b),
                           effect_shift_pp=factor.effects(a - b),
                           refit_minus_raw_pp=paired(a - raw),
                           refit_effect_minus_raw_pp=factor.effects(a - raw),
                           fixed_effect_minus_raw_pp=factor.effects(b - raw))
            block[method] = current
            print(region, method, "position", current["delta_pp"]["position"],
                  "refit minus fixed", current["refit_minus_fixed_pp"], flush=True)
        report[region] = block
    return report


def run(root, score, labels, workers):
    protocol, records = audit(root)
    out = root / "round13/refit"
    path = out / "paired.npz"
    z = factor.build(out, labels, protocol["rows"], records, workers) if score else arrays(path)
    fixed, previous, refs = controls(root, protocol, z)
    report = summarize(z, fixed, previous)
    if score:
        with path.open("xb") as stream:
            np.savez_compressed(stream, **z)
    report.update(code=digest(Path(__file__)), frozen=digest(out / "frozen.json"),
                  references=refs, paired=digest(path), purpose=protocol["purpose"],
                  seed=protocol["seed"], bootstrap=protocol["bootstrap"],
                  calibration_images=104, per_cell=dict(forwards=12, tokens=768),
                  scope="Post hoc sensitivity. Pooled 8-class mIoU in percent, empty union zero. "
                        "Pointwise paired 95% room-name bootstrap intervals in percentage points, "
                        "conditional on the fitted heads. delta_pp uses per-arm calibration. "
                        "effect_shift_pp subtracts shared-head effects from per-arm effects. "
                        "Interaction is indexed direction contrast minus ordinal direction contrast.")
    if score:
        save(out / "metrics.json", report)
    else:
        require(compare(report, read(out / "metrics.json")), "Changed refit results")
        print("PASS refitted heads, all raw cells, C4 indexed controls and paired room effects")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["score", "verify"])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--labels-root", type=Path, default=LABELS)
    args = parser.parse_args()
    require(args.workers > 0, "Worker count")
    run(ROOT / ("runs" if args.stage == "score" else "results"),
        args.stage == "score", args.labels_root, args.workers)
