"""Score frozen R16 outputs on the native 13-class grids, on CPU.

python -B scripts/paper/round16_labels.py score --workers 4
python -B scripts/paper/round16_labels.py verify

gt_sha is the original annotation file digest. Each prediction digest covers
the C-order uint8 label bytes, excluding its NumPy header. No model imports.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs/piers/paper20261109"
OUT = ROOT / "runs/round16/visual"
ARMS = ["d18", "s18", "d12", "s12"]
SIZES = {"dense": 100, "syn": 80, "replica": 86}
# stamp(sorted((key, group, part, rgb, GT_sha256))) from R11 active rows
# joined to the public sample indexes. R16 may change the order, not the cohort.
COHORT = "061408ed16123f15101df086daa44b0e0599706a2f27d02476d741f8264ac901"
MAPS = "61910948de493aa30e6c7c363d13bacdd654648d0fa7fc44941f02e63ec1a4ae"
# stamp(sorted((key, true_class_counts))) from R11 active *_paired.npz,
# hist[:, 0, 0].reshape(-1, 13, 13).sum(2), before reading R16 predictions.
SUPPORT = {
    "dense": "4293a4538cfdae28454ff62b46f13e48a7eb1a7890246687a6f12018bc2a5a3b",
    "syn": "f90d9d457fe85751209f6d99996332f8734fb760b8b3c298c114c56af0ab36f3",
    "replica": "24cb7f03bd74654d9b79882b5a087fa72f5169c3d025d958d7b9804ec0c2d34f",
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def stamp(record):
    return sha256(json.dumps(record, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def jobs(out, data):
    proto = (out / "protocol.json").read_bytes()
    p = json.loads(proto)
    lock = json.loads((out / "frozen.json").read_bytes())
    check(lock["protocol"] in {sha256(b).hexdigest() for b in (proto, proto.replace(b"\r\n", b"\n"))},
          "Protocol digest mismatch")
    rows = p["rows"]
    records = {r["key"]: r["sha"] for r in lock["records"]}
    check(p["arms"] == ARMS and Counter(r["part"] for r in rows) == SIZES, "Arms or split")
    check(len(rows) == len(records) == len(lock["records"]) == len({r["group"] for r in rows})
          and records.keys() == {r["key"] for r in rows}, "Unpaired keys or groups")
    cfg = json.loads((CFG / "tasks.json").read_bytes())
    names = ("densepass", "synpass")
    maps = {n: cfg[n+"13"]["map"] for n in names}
    check(stamp(list(maps.values())) == MAPS, "Changed label translation")
    index = {}
    for n in names:
        sample = json.loads((CFG / "datasets" / (n+"_samples.json")).read_bytes())["samples"]
        index[n] = {x["image_id"]: x for x in sample}
        check(len(sample) == len(index[n]), "Duplicate label keys")
    cohort, items = [], []
    for r in rows:
        k, part = r["key"], r["part"]
        check(re.fullmatch(r"[A-Za-z0-9_]+", k) and len(records[k]) == len(ARMS)
              and all(re.fullmatch("[0-9a-f]{64}", s) for s in records[k]), "Broken record "+k)
        n = names[0 if part == "dense" else 1]
        ref = index[n][k]
        h = 400 if part == "dense" else 1024
        check(ref["original_size"] == [2048, h] and ref["GT"]["root"] == "data"
              and r["rgb"] == ref["historical_canonical_png_sha256"], "Source mismatch "+k)
        path = Path(ref["GT"]["path"])
        check(not path.is_absolute() and ".." not in path.parts, "Invalid annotation path")
        cohort.append((k, r["group"], part, r["rgb"], ref["GT_sha256"]))
        items.append((k, records[k], out, data/path, ref["GT_sha256"], h, maps[n]))
    check(stamp(sorted(cohort)) == COHORT, "Cohort differs from R11")
    metadata = dict(ids=[r["key"] for r in rows], groups=[r["group"] for r in rows],
                    part=[r["part"] for r in rows], arms=ARMS, gt_sha=[t[4] for t in cohort])
    return items, metadata


def collect(job):
    from PIL import Image
    key, hashes, out, path, digest, height, mapping = job
    preds = []
    for arm, expected in zip(ARMS, hashes):
        a = np.load(out/arm/(key+".npy"), allow_pickle=False)
        check(a.dtype == np.uint8 and a.shape == (400, 2048) and a.max() < 13
              and sha256(a.tobytes()).hexdigest() == expected, "Bad prediction "+key+" "+arm)
        preds.append(a)
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == digest, "Annotation hash mismatch "+key)
    with Image.open(BytesIO(raw)) as im:
        labels = np.array(im)
    check(labels.shape == (height, 2048) and labels.dtype.kind in "iu"
          and labels.min() >= 0 and np.all((labels < len(mapping)) | (labels == 255)),
          "Bad label grid or id "+key)
    lut = np.full(256, 255, np.uint8)
    lut[:len(mapping)] = mapping
    gt = lut[labels]
    valid = gt != 255
    offset = gt[valid].astype(np.int32)*13
    # R7/R10/R11 project predictions onto the native annotation, never resize GT.
    src = np.arange(height)*400//height
    return np.stack([np.bincount(offset+a[src][valid], minlength=169).reshape(13, 13)
                     for a in preds]).astype(np.int64)


def verify(z, expected):
    check(set(z) == set(expected) | {"hist"} and all(np.array_equal(z[k], v)
          for k, v in expected.items()), "Archive metadata")
    h = z["hist"]
    check(h.shape == (266, 4, 13, 13) and h.dtype == np.int64 and h.min() >= 0,
          "Archive shape, type or counts")
    y = h.sum(3)
    check(np.all(y == y[:, :1]), "Unpaired truth counts")
    for part, ref in SUPPORT.items():
        sel = np.flatnonzero(np.asarray(z["part"]) == part)
        check(stamp(sorted((str(z["ids"][i]), y[i, 0].tolist()) for i in sel)) == ref,
              "Ground-truth marginals differ from R11 "+part)
        print(part, len(sel), "valid", int(y[sel, 0].sum()), flush=True)


def main(args):
    items, expected = jobs(args.out, args.data)
    path = args.out/"paired.npz"
    if args.stage == "score":
        check(not path.exists(), "paired.npz already exists")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            hist = np.stack(list(pool.map(collect, items)))
        verify(dict(hist=hist, **expected), expected)
        with path.open("xb") as f:
            np.savez_compressed(f, hist=hist, **expected)
    with np.load(path, allow_pickle=False) as f:
        verify(dict(f), expected)
    print("PASS R16 paired.npz", sha256(path.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["score", "verify"], nargs="?", default="score")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--data", type=Path, default=ROOT.parent/"data")
    parser.add_argument("--out", type=Path, default=OUT)
    main(parser.parse_args())
