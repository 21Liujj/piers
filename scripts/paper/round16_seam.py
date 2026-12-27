"""Separate R16 outdoor seam and interior contributions without any model import.

On the scoring host: python -u scripts/paper/round16_seam.py score --workers 4
On the archived results: python -B scripts/paper/round16_seam.py verify

Score reads the same frozen images and native annotations as round16_labels.py.
Verify reads count archives only, with the R11 lite seam as a label support check.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

from round16_labels import ARMS, OUT, ROOT, SIZES, check, jobs, np, verify as verify_full

ARCHIVE = ROOT / "results/round16/visual"
LITE = ROOT / "results/round11/lite"
PAIRS = [("s12", "d18"), ("s12", "s18"), ("d12", "d18")]
COLS = np.r_[0:128, 1920:2048]


def archive(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def collect(job):
    """Use the full-grid hashes and the same LUT/range checks as R16 full scoring."""
    from PIL import Image
    key, hashes, out, path, digest, height, mapping = job
    windows = []
    for arm, expected in zip(ARMS, hashes):
        a = np.load(out/arm/(key+".npy"), allow_pickle=False)
        check(a.shape == (400, 2048) and a.dtype == np.uint8 and a.max() < 13
              and sha256(a.tobytes()).hexdigest() == expected, "Bad prediction "+key+" "+arm)
        windows.append(a[:, COLS])
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == digest, "Annotation hash mismatch "+key)
    with Image.open(BytesIO(raw)) as im:
        labels = np.array(im)
    check(labels.shape == (height, 2048) and labels.dtype.kind in "iu"
          and labels.min() >= 0 and np.all((labels < len(mapping)) | (labels == 255)),
          "Bad label grid or id "+key)
    lut = np.full(256, 255, np.uint8)
    lut[:len(mapping)] = mapping
    gt = lut[labels[:, COLS]]
    valid = gt != 255
    src = np.arange(height)*400//height
    offset = gt[valid].astype(np.int32)*13
    return np.stack([np.bincount(offset+a[src][valid], minlength=169).reshape(13, 13)
                     for a in windows]).astype(np.int64)


def check_seam(z, meta):
    check(set(z) == {"ids", "arms", "hist"} and np.array_equal(z["ids"], meta["ids"])
          and np.array_equal(z["arms"], ARMS), "Seam keys, ordering or arms")
    h = z["hist"]
    check(h.shape == (266, 4, 13, 13) and h.dtype == np.int64 and h.min() >= 0,
          "Invalid seam counts")
    truth = h.sum(-1)
    area = np.where(np.asarray(meta["part"]) == "dense", 400, 1024)*len(COLS)
    check(np.all(truth == truth[:, :1]) and np.all(truth[:, 0].sum(1) <= area),
          "Different class support or impossible area")


def score(out, data, workers):
    items, meta = jobs(out, data)
    dest = out/"seam.npz"
    check(not dest.exists() and workers > 0, "Existing seam.npz or invalid worker count")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        h = np.stack(list(pool.map(collect, items)))
    z = dict(ids=meta["ids"], arms=ARMS, hist=h)
    check_seam(z, meta)
    with dest.open("xb") as f:
        np.savez_compressed(f, **z)
    saved = archive(dest)
    check_seam(saved, meta)
    check(np.array_equal(h, saved["hist"]), "Seam write mismatch")
    print("PASS R16 seam.npz", sha256(dest.read_bytes()).hexdigest(), flush=True)


def regions(full, seam):
    """Check each class on every native image against the older matched labels."""
    ref = json.loads((LITE/"metrics.json").read_bytes())
    interior = full["hist"] - seam["hist"]
    check(interior.min() >= 0 and np.array_equal(seam["hist"] + interior, full["hist"]),
          "Not a disjoint partition of the full confusion")
    for part, n in SIZES.items():
        sel = np.flatnonzero(full["part"] == part)
        path = LITE/(part+"_paired.npz")
        check(sha256(path.read_bytes()).hexdigest() == ref[part]["paired"], "R11 digest "+part)
        old = archive(path)
        lookup = {k: i for i, k in enumerate(old["ids"])}
        ids = full["ids"][sel]
        check(len(lookup) == len(old["ids"]) == len(sel) == n and set(ids) == set(lookup),
              "R11 cohort "+part)
        idx = [lookup[k] for k in ids]
        check(np.array_equal(full["groups"][sel], old["groups"][idx])
              and len(set(full["groups"][sel])) == n, "Unpaired sampling groups "+part)
        previous = old["hist"][idx, old["arms"].tolist().index("line")]
        for region, h in (("full", full["hist"]), ("seam128", seam["hist"]), ("interior", interior)):
            j = old["regions"].tolist().index(region)
            truth = previous[:, j].reshape(n, 13, 13).sum(-1)
            check(np.all(h[sel].sum(-1) == truth[:, None, :]), "R11 support "+part+" "+region)
    return interior


def summarize(h, w):
    hits = h.diagonal(axis1=-1, axis2=-2)
    union = h.sum(-1)+h.sum(-2)-hits
    numer = w @ hits.reshape(len(h), -1)
    denom = w @ union.reshape(len(h), -1)
    m = (100*numer/denom.clip(1)).reshape(len(w), len(ARMS), 13).mean(-1)
    scores = {arm: m[:, i] for i, arm in enumerate(ARMS)}
    report = [f"{a}={q[0]:.6f}" for a, q in scores.items()]
    for a, b in PAIRS:
        d = scores[a]-scores[b]
        lo, hi = np.quantile(d[1:], [.025, .975])
        report.append(f"{a}-{b}={d[0]:+.6f} [{lo:+.6f},{hi:+.6f}]")
    return "  ".join(report)


def verify(out):
    _, meta = jobs(out, Path("."))
    full = archive(out/"paired.npz")
    seam = archive(out/"seam.npz")
    verify_full(full, meta)
    check_seam(seam, meta)
    interior = regions(full, seam)
    print("Pooled mIoU %, paired differences in pp [95%], 10000 draws, seed 1234.")
    for part, n in SIZES.items():
        rng = np.random.default_rng(1234)
        w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), 10000)])
        sel = full["part"] == part
        for region, data in (("seam128", seam["hist"]), ("interior", interior)):
            h = data[sel]
            print(part, region, "valid", int(h[:, 0].sum()), summarize(h, w), flush=True)
    print("PASS R16 seam.npz", sha256((out/"seam.npz").read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["score", "verify"])
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--data", type=Path, default=ROOT.parent/"data")
    args = p.parse_args()
    if args.stage == "score":
        score(args.out or OUT, args.data, args.workers)
    else:
        verify(args.out or ARCHIVE)
