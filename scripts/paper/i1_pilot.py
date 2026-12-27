"""R0–R2: CPU replay of frozen masks, source samples and common-action ceilings."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "experiments/paper20261109/runtime"
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/piers"), str(RUNTIME)]

from feature_core import FEATURE_NAMES, build_context
from full_model_fusion import SOURCE_CLASSES, requested_probabilities
from full_model_fusion_v3 import FrozenCooperation
from predictor import load_calibrator
from soft_core import soft_correct
from piers_ljj.collaboration.action_ledger import (
    build_actions, counts, partition_old, score_actions, transitions,
)


CALIBRATORS = ROOT / "assets/paper20261109/calibrators"
SEED = 1234
FRACTIONS = (0.001, 0.01, 0.05, 0.10, 0.25, 1.0)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Checksum mismatch: {path}")


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_candidates(folder, row, *, wrap):
    meta = read(folder / "metadata.json")
    starts = [0, 512, 1024, 1536] if wrap else [0, 512, 1024]
    if (meta["status"] != "complete" or meta["no_GT_read"] is not True
            or meta["path"] != row["path"] or meta["image_id"] != row["image_id"]
            or meta["shape"] != [400, 2048] or [v["x_start"] for v in meta["fovs"]] != starts):
        raise ValueError(f"Incompatible cached evidence: {folder}")
    bank = [(q["raw_text"], q["ontology"]["map13"]) for q in meta["queries"]]
    if bank[:13] != list(zip(SOURCE_CLASSES, range(13))):
        raise ValueError(f"Unexpected query mapping: {folder}")
    with np.load(folder / "candidates.npz", allow_pickle=False) as z:
        if tuple(z["shape"]) != (400, 2048):
            raise ValueError(f"Invalid mask shape: {folder}")
        masks = np.unpackbits(z["masks_packed"], axis=2, count=2048).astype(bool)
    return meta, masks


def source_replay(source, model, out, writer):
    manifest = source / "manifests/source_all306.json"
    label_map = source / "calibration_labels.json"
    info = read(source / "feature_pipeline/dataset_summary.json")
    if hashlib.sha256(manifest.read_bytes() + label_map.read_bytes()).hexdigest() != info["source_manifest_sha256"]:
        raise ValueError("Source manifest changed")
    images = {r["image_id"]: r for r in read(manifest)["images"]}
    labels = {r["image_id"]: r for r in read(label_map)["images"]}
    report = {}
    for file in sorted((source / "teacher").glob("*.npz")):
        key = file.stem
        row = images[key]
        verify(Path(row["path"]), row["RGB_sha256"])
        folder = source / "text" / key
        meta, masks = load_candidates(folder, row, wrap=False)
        qids = [q["query_id"] for q in meta["queries"]]
        with np.load(file, allow_pickle=False) as z:
            if str(z["image_id"]) != key:
                raise ValueError("Wrong teacher image")
            probs, stored = z["probs"], z["label"]
        ctx = build_context(meta, masks, probs, stored)
        _, base = requested_probabilities(probs, SOURCE_CLASSES)
        _, projected = requested_probabilities(ctx.probs, SOURCE_CLASSES)
        empty = np.zeros_like(stored, bool)
        unchanged, *_ = soft_correct(ctx.probs, stored, np.full_like(stored, 255),
                                     np.zeros_like(stored, np.float32), empty)
        if not np.array_equal(stored, unchanged) or not np.array_equal(base, projected):
            raise ValueError("No-op changes labels")
        old, audit, guided = model.apply(meta, masks, probs, stored, qids, qids, SOURCE_CLASSES)
        roi = np.zeros_like(base, bool)
        roi[:, 512:1536] = True
        actions = build_actions(base, meta, masks, wrap=False, roi=roi)
        text = np.stack([guided[qid] for qid in qids[:11]])
        np.savez_compressed(out / f"{key}.npz", base=base, old=old, regions=actions.regions,
                            replace=actions.replace, add=actions.add, independent=actions.masks,
                            guided=text, roi=roi)

        label = labels[key]
        gt_path = Path(label["calibration_GT13_path"])
        if (label["source_original_id"] != row["source_original_id"]
                or not gt_path.resolve().is_relative_to(source / "labels" / label["role"])):
            raise ValueError("Unpaired source label")
        verify(gt_path, label["calibration_GT13_sha256"])
        gt = np.asarray(Image.open(gt_path))
        valid = roi & (gt != 255)
        summary, regions = score_actions(actions, old, gt, seed=SEED)
        writer.writerows((key, *line) for line in regions)
        summary.update(split=label["role"], no_op_verified=True,
                       fp16_projection_differences=int((base != stored).sum()),
                       eligible_whole_image=audit["I1_semantic"]["eligible_pixels"],
                       old_semantic_roi=transitions(base, old, gt, valid),
                       old_text_roi={SOURCE_CLASSES[i]: transitions(actions.masks[i], text[i], gt == i, valid)
                                     for i in range(11)},
                       input_hashes={p.name: digest(p) for p in
                                     (file, folder / "metadata.json", folder / "candidates.npz", gt_path)})
        report[key] = summary
    if {r["split"] for r in report.values()} != {"fit", "validation"}:
        raise ValueError("Need both fit and validation smoke examples")
    return report


def source_samples(source, split):
    folder = source / "feature_pipeline"
    info = read(folder / "dataset_summary.json")
    verify(RUNTIME / "feature_core.py", info["feature_core_sha256"])
    file = folder / f"{split}_samples.npz"
    verify(file, info["datasets"][split]["sha256"])
    with np.load(file, allow_pickle=False) as data:
        x = data["X"]
        if list(info["feature_names"]) != FEATURE_NAMES or x.shape[1] != 31:
            raise ValueError("Source feature schema mismatch")
        keep = (x[:, 4] == 0) & (data["class_id"] < 11)
        y = data["Y"][keep].astype(np.int8)
        weight = data["weight"][keep].astype(float)
        if np.any(y.sum(1) > 1) or not np.all(np.isfinite(weight) & (weight > 0)):
            raise ValueError("Invalid disagreement labels or weights")
        return (x[keep], y[:, 0]-y[:, 1], weight, data["image_index"][keep],
                data["image_ids"], data["source_original_ids"])


def weighted_curve(scores, gains, weight):
    """Rank a crop's sampled class/FoV rows, splitting only the final row's mass."""
    order = np.argsort(-scores, kind="stable")
    w = weight[order]
    g = gains[order]
    cumulative = np.r_[0, w.cumsum()]
    budgets = cumulative[-1] * np.array(FRACTIONS)
    corrected = np.interp(budgets, cumulative, np.r_[0, (w * (g == 1)).cumsum()])
    harmed = np.interp(budgets, cumulative, np.r_[0, (w * (g == -1)).cumsum()])
    return np.column_stack((budgets, corrected, harmed))


def paired_intervals(groups, reference):
    """Group rows are (mass, corrected, harmed); resample complete images together."""
    n = len(groups[reference])
    draws = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), 10000)

    def rates(values):
        m, c, h = (draws @ values).T
        if (m <= 0).any():
            raise ValueError("No edits in a bootstrap draw; risk is undefined")
        return np.column_stack(((c-h)/m, h/m))

    baseline = rates(groups[reference])
    return {name: np.quantile(rates(values)-baseline, [0.025, 0.975], axis=0).T.tolist()
            for name, values in groups.items() if name != reference}


def sample_diagnostic(source, model, out):
    fit_hash = read(source / "feature_pipeline/dataset_summary.json")["datasets"]["fit"]["sha256"]
    for head in ("text_only", "teacher_only", "full"):
        meta = read(CALIBRATORS / f"{head}.json")["metadata"]
        if (meta["fit_samples_sha256"] != fit_hash or meta["target_GT_reads"] != 0
                or not meta["no_validation_gradient_or_early_stopping"]):
            raise ValueError(f"Incompatible source calibrator: {head}")
    x, y, w, _, _, train_ids = source_samples(source, "fit")
    # Closed-form ridge on source fit only; coefficients are never tuned on validation.
    mean = np.average(x, weights=w, axis=0)
    scale = np.sqrt(np.average((x-mean)**2, weights=w, axis=0))
    scale[scale == 0] = 1
    z = (x-mean)/scale
    intercept = np.average(y, weights=w)
    w /= w.sum()
    beta = np.linalg.solve((z.T*w) @ z + 0.001*np.eye(z.shape[1]), (z.T*w) @ (y-intercept))
    del x, y, w, z
    x, g, w, image, crops, originals = source_samples(source, "validation")
    if set(train_ids) & set(originals):
        raise ValueError("Source fit/validation overlap")
    p_text = model.text.predict_np(x)[:, 0]
    p_teacher = model.teacher.predict_np(x)[:, 1]
    full = load_calibrator(CALIBRATORS / "full.npz").predict_np(x)
    scores = {
        "random": np.random.default_rng(SEED).random(len(g)),
        "entropy": x[:, 2],
        "text_only": p_text,
        "separate_difference": p_text - p_teacher,
        "full_difference": full[:, 0] - full[:, 1],
        "direct_ridge": (x-mean)/scale @ beta + intercept,
        "oracle": g,
    }
    results, groups = {}, {}
    unique, group = np.unique(originals, return_inverse=True)
    with (out / "source_curves.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["original", "crop", "score", "coverage", "mass", "corrected", "harmed"])
        for name, score in scores.items():
            total = np.zeros((len(FRACTIONS), 3))
            groups[name] = np.zeros((len(unique), len(FRACTIONS), 3))
            for i, crop in enumerate(crops):
                take = image == i
                curve = weighted_curve(score[take], g[take], w[take])
                groups[name][group[i]] += curve
                total += curve
                for coverage, values in zip(FRACTIONS, curve):
                    writer.writerow([originals[i], crop, name, coverage, *values])
            results[name] = {str(q): {"net_per_change": (c-h)/m, "harm_rate": h/m}
                             for q, (m, c, h) in zip(FRACTIONS, total)}
    intervals = {str(q): paired_intervals({k: v[:, j] for k, v in groups.items()}, "text_only")
                 for j, q in enumerate(FRACTIONS)}
    return dict(fit_originals=len(set(train_ids)), validation_originals=len(set(originals)),
                crops=len(crops), rows=len(x), coverage_unit="weighted class/FoV rows per crop; not unique pixels",
                curves=results, paired95_vs_text_only=intervals)


def dense_diagnostic(runs, out, writer):
    pair = runs / "DENSEPASS-PAIRED-COMPLETE-V3-20261109-r1"
    semantic = runs / "MEMORY-COMPONENT-CONTROLS-CANONICAL13-20261109/i2_B2"
    inputs = read(pair / "inputs/manifest.json")["images"]
    spec = read(pair / "SCORER_ONLY_INDEX.json")
    labels = {i["image_id"]: i for i in spec["images"]}
    task = read(ROOT / "configs/piers/paper20261109/tasks.json")["densepass13"]
    if (spec["map19_to13"] != task["map"] or spec["classes"] != task["classes"]
            or len(inputs) != 100 or len(labels) != 100 or {i["image_id"] for i in inputs} != labels.keys()):
        raise ValueError("DensePASS protocol mismatch")
    lut = np.full(256, 255, np.uint8)
    lut[:19] = task["map"]
    reports = {}
    for j, row in enumerate(inputs):
        key = row["image_id"]
        verify(Path(row["path"]), row["input_sha256"])
        folder = pair / "text" / key
        meta, masks = load_candidates(folder, row, wrap=True)
        before, after = semantic / key, pair / "full" / key
        audits = [read(p / "audit.json") for p in (before, after)]
        if any(a["input_sha256"] != row["input_sha256"] for a in audits):
            raise ValueError(f"Unpaired input: {key}")
        for field in ("checkpoint_sha256", "I3_selected_windows", "memory", "I3_budget"):
            if audits[0]["semantic"][field] != audits[1]["semantic"][field]:
                raise ValueError(f"Unpaired {field}: {key}")
        for p, audit in zip((before, after), audits):
            verify(p / "prediction.png", audit["prediction_sha256"])
        base = np.asarray(Image.open(before / "prediction.png"))
        old = np.asarray(Image.open(after / "prediction.png"))
        actions = build_actions(base, meta, masks, wrap=True, roi=np.ones_like(base, bool))
        np.savez_compressed(out / f"{key}.npz", regions=actions.regions, replace=actions.replace,
                            add=actions.add, independent=np.packbits(actions.masks, axis=2))
        gt_path = Path(labels[key]["GT_path"])
        verify(gt_path, labels[key]["GT_sha256"])
        raw = np.asarray(Image.open(gt_path))
        if not np.isin(raw, [*range(19), 255]).all():
            raise ValueError(f"Unexpected GT ID: {key}")
        gt = lut[raw]
        summary, regions = score_actions(actions, old, gt, seed=SEED+j)
        writer.writerows((key, *line) for line in regions)
        summary["old_all"] = transitions(base, old, gt, gt != 255)
        summary["partition"] = partition_old(actions, old, gt)
        if (summary["partition"]["common"] != summary["matched_valid"]["old_common"]
                or sum(v["M"] for v in summary["partition"].values()) != summary["old_all"]["M"]):
            raise ValueError(f"Unaccounted old edits: {key}")
        summary["hashes"] = dict(input=row["input_sha256"], gt=labels[key]["GT_sha256"],
                                 base=audits[0]["prediction_sha256"], old=audits[1]["prediction_sha256"],
                                 metadata=digest(folder / "metadata.json"), masks=digest(folder / "candidates.npz"))
        reports[key] = summary
    save(out / "dense_images.json", reports)
    records = list(reports.values())

    def combine(values):
        return counts(*(sum(v[k] for v in values) for k in ("C", "H", "O")))

    totals = {k: combine([r[k] for r in records])
              for k in ("old_all", "all_hard", "all_text_delete", "all_text_add")}
    totals["partition"] = {k: combine([r["partition"][k] for r in records])
                           for k in records[0]["partition"]}
    groups = {}
    for name in records[0]["matched_valid"]:
        totals[name] = combine([r["matched_valid"][name] for r in records])
        groups[name] = np.array([[r["matched_valid"][name][k] for k in ("M", "C", "H")]
                                 for r in records])
    totals["paired95_vs_old_common"] = paired_intervals(groups, "old_common")
    for key in ("valid_pixels", "competing_before_void_filter", "region_oracle_unlimited_G",
                "pixel_oracle_unlimited_G", "fractional_region_upper_matched_G"):
        totals[key] = sum(r[key] for r in records)
    totals["zero_budget_images"] = sum(r["matched_valid"]["old_common"]["M"] == 0 for r in records)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path, help="Historical piers-main/runs (read only)")
    parser.add_argument("--out", required=True, type=Path, help="New output directory below research runs/")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    runs, out = args.runs.resolve(), args.out.resolve()
    if not out.is_relative_to(ROOT / "runs") or out.is_relative_to(runs):
        raise ValueError("Use a separate research runs subdirectory")
    out.mkdir(parents=True, exist_ok=False)
    source = runs / "I1-reliable-20261107_1535/source_calibration"
    model = FrozenCooperation(ROOT, CALIBRATORS)
    files = [Path(__file__), ROOT / "src/piers_ljj/collaboration/action_ledger.py",
             *sorted(CALIBRATORS.glob("*.npz")), source / "feature_pipeline/dataset_summary.json",
             source / "manifests/source_all306.json", source / "calibration_labels.json"]
    report = dict(scope="CPU pilot; source-only fitting; DensePASS development replay, not an independent test",
                  paired95="10000 original-image paired draws; [delta G/M CI, delta H/M CI]",
                  seed=SEED, numpy=np.__version__, opencv=cv2.__version__,
                  hashes={str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p.relative_to(runs)): digest(p)
                          for p in files})
    with (out / "regions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "region", "b", "a", "text_action", "valid_area", "old_adopted",
                         "semantic_C", "semantic_H", "semantic_O", "text_C", "text_H"])
        report["source_smoke"] = source_replay(source, model, out, writer)
        report["source_validation"] = sample_diagnostic(source, model, out)
        report["dense_development"] = dense_diagnostic(runs, out, writer)
    save(out / "summary.json", report)
    print("Completed CPU replay:", out / "summary.json")


if __name__ == "__main__":
    main()
