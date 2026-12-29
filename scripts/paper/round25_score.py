"""Score frozen R25 projections or replay the public paired counts on CPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from round9_verify import interval, replay, weights
from round15_score import compare
from round16_labels import SIZES, jobs, verify
from round16_seam import archive, check_seam
from round25_visual import (ARMS, OUT, PRIOR, REF, ROOT, digest, manifest, protocol,
                            read, require, save)

DEST = ROOT / "results/round25"
NEW = list(ARMS)[1:]
PAIRS = [(arm, "s12") for arm in NEW] + [("context", "edge"), ("center", "first"),
        ("joint", "context"), ("joint", "center")]


def collect(job):
    item, hashes = job
    key, _, _, path, expected, height, mapping = item
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, "Annotation changed: " + key)
    with Image.open(BytesIO(raw)) as image:
        labels = np.array(image)
    require(labels.shape == (height, 2048) and labels.dtype.kind in "iu" and labels.min() >= 0
            and np.all((labels < len(mapping)) | (labels == 255)), "Bad labels: " + key)
    lut = np.full(256, 255, np.uint8)
    lut[:len(mapping)] = mapping
    truth = lut[labels]
    valid = truth != 255
    region = np.ones(2048, dtype=np.int32)
    region[128:-128] = 0
    offset = (truth.astype(np.int32) * 13 + region * 169)[valid]
    source = np.arange(height) * 400 // height
    counts = []
    for arm in NEW:
        pred = np.load(OUT / arm / (key + ".npy"), allow_pickle=False)
        require(pred.shape == (400, 2048) and pred.dtype == np.uint8 and pred.max() < 13
                and sha256(pred.tobytes()).hexdigest() == hashes[arm], "Bad prediction: " + key + arm)
        counts.append(np.bincount(offset + pred[source][valid], minlength=338).reshape(2, 13, 13))
    return np.stack(counts)


def frozen(folder, ids):
    plan = read(folder / "protocol.json")
    lock = read(folder / "frozen.json")
    require(lock["protocol"] == digest(folder / "protocol.json") and
            plan == protocol(manifest(ROOT / "results/round10")), "R25 protocol mismatch")
    records = lock["records"]
    require([(row["key"], row["arm"]) for row in records] == [(key, arm) for key in ids for arm in NEW],
            "Missing, duplicate or reordered predictions")
    hashes = {key: {} for key in ids}
    for row in records:
        arm = row["arm"]
        cells = row["cells"]
        require(len(cells) == 8 and 0 < min(cells) <= max(cells) <= 64 and
                (ARMS[arm][0] == "original" or min(cells) == 64), "Invalid coverage audit")
        hashes[row["key"]][arm] = row["sha"]
    return hashes


def summarize(hist):
    values = replay(hist.reshape(len(hist), len(ARMS), 169), list(ARMS), weights(len(hist)))
    delta = {left + "-" + right: interval(values[left] - values[right]) for left, right in PAIRS}
    delta["interaction"] = interval(values["joint"] - values["context"] - values["center"] + values["s12"])
    total = hist.sum(0)
    hits = total.diagonal(axis1=1, axis2=2)
    union = total.sum(1) + total.sum(2) - hits
    return dict(miou={arm: float(series[0]) for arm, series in values.items()}, delta_pp=delta,
                iou=dict(zip(ARMS, (100 * hits / union.clip(1)).tolist())))


def run(stage, workers):
    items, meta = jobs(REF, ROOT.parent / "data")
    full, seam = archive(REF / "paired.npz"), archive(REF / "seam.npz")
    verify(full, meta)
    check_seam(seam, meta)
    score = stage == "score"
    folder = OUT if score else DEST
    hashes = frozen(folder, meta["ids"])
    paired = DEST / "paired.npz"
    if score:
        require(not DEST.exists() and workers > 0, "Existing output or bad worker count")
        tasks = [(item, hashes[item[0]]) for item in items]
        with ProcessPoolExecutor(workers) as pool:
            counts = np.stack(list(pool.map(collect, tasks)))
    else:
        data = archive(paired)
        require(data["ids"].tolist() == meta["ids"] and data["arms"].tolist() == NEW and
                data["regions"].tolist() == ["interior", "seam"], "Archive layout")
        counts = data["hist"]
    require(counts.shape == (266, len(NEW), 2, 13, 13) and counts.dtype == np.int64
            and counts.min() >= 0, "Invalid count tensor")
    baseline = PRIOR.index("s12")
    old_seam = seam["hist"][:, baseline]
    old = np.stack([full["hist"][:, baseline] - old_seam, old_seam], axis=1)
    require(np.all(counts.sum(-1) == old[:, None].sum(-1)), "Different per-image label support")
    hist = np.concatenate([old[:, None], counts], axis=1)
    parts = {}
    for part, size in SIZES.items():
        sample = hist[full["part"] == part]
        require(len(sample) == size, "Wrong cohort")
        parts[part] = dict(images=size, full=summarize(sample.sum(2)), seam=summarize(sample[:, :, 1]),
                           interior=summarize(sample[:, :, 0]))
        for region in ("full", "seam", "interior"):
            report = parts[part][region]
            print(part, region, {name: round(value, 4) for name, value in report["miou"].items()})
            for name in read(folder / "protocol.json")["primary"].get(region, []):
                print(name, np.round(report["delta_pp"][name], 4))
    if score:
        DEST.mkdir(exist_ok=False)
        for name in ("protocol.json", "frozen.json"):
            save(DEST / name, read(OUT / name))
        with paired.open("xb") as stream:
            np.savez_compressed(stream, ids=meta["ids"], arms=NEW, regions=["interior", "seam"], hist=counts)
    result = dict(parts=parts, scorer=digest(Path(__file__)), paired=digest(paired),
                  frozen=digest(folder / "frozen.json"), full_ref=digest(REF / "paired.npz"),
                  seam_ref=digest(REF / "seam.npz"))
    if score:
        save(DEST / "metrics.json", result)
    else:
        require(compare(result, read(DEST / "metrics.json")), "R25 metrics mismatch")
    print("PASS R25", stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["score", "verify"])
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.stage, args.workers)