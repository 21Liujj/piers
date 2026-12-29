"""Verify R51 I1 damage bounds against paired native pixels. Public verify needs NumPy only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import round51_i1 as bounds
from round51_i1 import ROOT, PAIRS, COSTS, ci, require

PUBLIC = ROOT / "results/round48_49/cvrg"
OUT = ROOT / "runs/round48_49/cvrg/s12"
REPORT = ROOT / "results/round51/harm.json"
ARMS = sorted({arm for pair in PAIRS for arm in pair})


def digest(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def edit_table(edits, new, old):
    if (new, old) in edits:
        return edits[new, old]
    return edits[old, new][:, [0, 1, 3, 2, 4]]


def pixel_counts(labels, cell, masks):
    """Per true-class and region counts. 'cell' is 13 * seam_flag + true label."""
    rows = []
    for new, old in PAIRS:
        prev, curr = masks[old], masks[new]
        changed = prev != curr
        harmed = changed & (prev == labels)
        switched = changed & (prev != labels) & (curr != labels)
        row = np.stack([np.bincount(cell[mask], minlength=26) for mask in (harmed, switched)])
        rows.append(row.reshape(2, 2, 13))
    return np.stack(rows)


def collect(job):
    from PIL import Image
    import round48_49_score as old

    name, folder, lookup, row, lock, expected, canonical = job
    path = folder / "all-rgb-masks" / name
    require(sha256(path.read_bytes()).hexdigest() == row["sha256"]["all-rgb-masks"], "GT hash " + name)
    with Image.open(path) as image:
        require(image.mode == "RGB" and image.size == (old.W, old.H), "Native GT geometry")
        rgb = np.asarray(image, dtype=np.uint32)
        packed = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    codes, index = np.unique(packed.ravel(), return_inverse=True)
    require(set(codes.tolist()) <= lookup.keys(), "Unrecognized GT palette")
    truth = np.array([lookup[k][1] for k in codes], dtype=np.uint8)[index].reshape(old.H, old.W)
    valid = truth < 13
    cell = (truth.astype(np.int32) + 13 * old.SEAM)[valid]
    raw, native = {}, {}
    with np.load(OUT / Path(name).with_suffix(".npz"), allow_pickle=False) as archive:
        for arm in ARMS:
            raw[arm] = archive[arm]
            require(old.fingerprint(raw[arm]) == lock["sha"][arm], "Canonical prediction " + name + arm)
            mask = raw[arm][np.ix_(old.Y, old.X)]
            require(sha256(mask.tobytes()).hexdigest() == lock["native"][arm], "Native prediction " + name + arm)
            native[arm] = mask[valid]
            hist = np.bincount(13 * cell + native[arm], minlength=338).reshape(2, 13, 13)
            require(np.array_equal(hist, expected[arm]), "Confusion drift " + name + arm)
    require([int((raw[a] != raw[b]).sum()) for a, b in PAIRS] == canonical, "Canonical edit counts")
    return pixel_counts(truth[valid], cell, native)


def recount(folder, workers, ids, hist, edits):
    import round48_49_score as old
    meta, rows, records = old.metadata()
    require(meta["ids"] == ids and set(ARMS) <= set(old.BLOCKS["s12"]), "Different prediction population")
    with np.load(old.COUNTS, allow_pickle=False) as f:
        require(f["gt_sha"].tolist() == meta["gt_sha"] and f["lock"].item() == meta["lock"]
                and f["protocol"].item() == meta["protocol"] and f["intake"].item() == meta["intake"],
                "Reference digest mismatch")
    lookup = old.intake.palette(folder, old.read(old.intake.DESIGN))
    canonical = np.stack([edit_table(edits, a, b)[:, 0] for a, b in PAIRS], axis=1)
    tasks = [(row["name"], folder, lookup, row, records[key], {arm: hist[arm][i] for arm in ARMS},
              canonical[i].tolist()) for i, (key, row) in enumerate(zip(ids, rows, strict=True))]
    with ProcessPoolExecutor(workers) as pool:
        return np.stack(list(pool.map(collect, tasks)))


def validate_cells(before, after, counts, edits):
    """Use both edit totals and per-cell feasibility to check every public subtotal."""
    harmed, switched = counts[:, 0], counts[:, 1]
    b, a = [v.diagonal(axis1=-2, axis2=-1) for v in (before, after)]
    hits_both = b - harmed
    gained = a - hits_both
    same_wrong = before.sum(-1) - a - harmed - switched
    common_wrong = np.minimum(before, after).sum(-1) - np.minimum(a, b)
    require(np.all(hits_both >= 0) and np.all(gained >= 0) and np.all(same_wrong >= 0)
            and np.all(same_wrong <= common_wrong), "Impossible joint counts")
    changes = np.stack([item.sum((1, 2)) for item in (gained, harmed, switched)], axis=1)
    require(np.array_equal(changes, edits[:, 2:]) and np.array_equal(changes.sum(1), edits[:, 1]),
            "R48-49 edit accounting")
    return harmed, gained


def evaluate(new, old, counts, hist, gt, edits, ref, draws):
    before, after = hist[old], hist[new]
    change = edit_table(edits, new, old)
    harmed, gained = validate_cells(before, after, counts, change)
    mass = gt.sum(1)
    positive = mass[:, :11] > 0
    large = mass >= bounds.LARGE
    large[:, 11:] = False
    low, high = bounds.harm_bounds(before, after, change, large)
    large_h = (harmed * large[:, None]).sum(1)
    large_g = (gained * large[:, None]).sum(1)
    damage = large_h.sum(1)
    require(np.all((low <= damage) & (damage <= high)), "Observed harm outside per-image bounds")
    valid = draws @ mass.sum(1)
    d = (gained - harmed).sum(1)[:, :11]
    recall = 100 * (draws @ (d / mass[:, :11].clip(1)).sum(1)) / (draws @ positive.sum(1))
    dfp = (after - before).sum((1, 2))[:, :11]
    growth = (np.maximum(dfp, 0) * ~positive).sum(1)
    Aplus, H = [100 * (draws @ v) / valid for v in (growth, damage)]
    gross = ref["gross"]
    for values, target in [(recall, ref["recall_pp"]), (Aplus, gross["A_plus_pp"]),
                           (draws @ low, gross["harmed_large_lower"]), (draws @ high, gross["harmed_large_upper"]),
                           (draws @ (damage - large_g.sum(1)), ref["large_net_loss"])]:
        require(np.allclose(ci(values), target, rtol=0, atol=1e-9), "I1 reference mismatch")
    grid = {}
    for lam, mu in COSTS:
        key = f"{lam},{mu}"
        exact = ci(recall - lam * Aplus - mu * H)
        band = ref["cost_grid"][key]
        require(np.all(np.array(band["gross_lower"]) <= np.array(exact) + 1e-9)
                and np.all(np.array(exact) <= np.array(band["gross_upper"]) + 1e-9), "Cost interval drift")
        grid[key] = exact
    require(np.all(H + Aplus > 0), "Zero cost slope")
    price = ci(recall / (H + Aplus))
    lo, hi = gross["equal_price_outer"]
    require(lo - 1e-9 <= price[0] <= hi + 1e-9, "Equal-price crossing outside bounds")
    return dict(harmed_large=ci(draws @ damage), gained_large=ci(draws @ large_g.sum(1)),
                large_harm_share_pct=ci(100 * (draws @ damage) / (draws @ change[:, 3])),
                harmed_large_by_class=large_h.sum(0).tolist(), gained_large_by_class=large_g.sum(0).tolist(),
                outer_pixel_bounds=[int(low.sum()), int(high.sum())], H_pp=ci(H), A_plus_pp=ci(Aplus),
                recall_pp=ci(recall), gross=grid, signed_equal_price=price)


def build(stage, folder, workers):
    hist, _, edits, gt, _ = bounds.load()
    ref = json.loads(bounds.OUTPUT.read_bytes())
    require(bounds.same(bounds.analyze(), ref), "R51 bounds replay")
    with np.load(PUBLIC / "paired.npz", allow_pickle=False) as f:
        ids, classes = f["ids"].tolist(), f["classes"].tolist()
    if stage == "verify":
        counts = np.asarray(json.loads(REPORT.read_bytes())["counts"])
    else:
        counts = recount(folder, workers, ids, hist, edits)
    require(counts.shape == (76, 6, 2, 2, 13) and counts.dtype.kind == "i" and counts.min() >= 0
            and counts.max() <= 1664 * 832, "Unexpected public subtotals")
    draws = np.vstack([np.ones(76), np.random.default_rng(1234).multinomial(76, [1 / 76] * 76, 10000)])
    reports = {}
    for j, (new, old) in enumerate(PAIRS):
        key = new + "-" + old
        reports[key] = evaluate(new, old, counts[:, j], hist, gt, edits, ref["contrasts"][key], draws)
    return dict(code=digest(Path(__file__)), bounds=digest(bounds.OUTPUT), source=ref["inputs"],
                axes=dict(ids=ids, pairs=[list(pair) for pair in PAIRS], changes=["harmed", "wrong_to_wrong"],
                          regions=["interior", "seam"], true_class=classes),
                notes="New minus old. Native valid pixels from R48-49 frozen masks. Large = first 11 channels "
                "with >=100000 whole-image GT pixels. Gross = recall_pp - lambda*A_plus_pp - mu*H_pp. "
                "H counts old-correct pixels made wrong in large classes. A_plus counts positive increases "
                "in absent image-class areas. These risks may overlap. Signed equal-price crossing divides "
                "recall change by A_plus + H. Negative values imply no gain at any nonnegative common price. "
                "Intervals use 10000 paired image draws, seed 1234, percentile 95%, unresolved sites. "
                "Public verify checks subtotals and sensitivity. Recount also needs private masks.",
                contrasts=reports, counts=counts.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["compute", "verify", "recount"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--data", type=Path, default=ROOT.parent / "data_extra/CVRG-Pano")
    args = parser.parse_args()
    require(args.stage != "compute" or not REPORT.exists(), "Existing harm results")
    result = build(args.stage, args.data, args.workers)
    if args.stage == "compute":
        REPORT.parent.mkdir(exist_ok=True, parents=True)
        with REPORT.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
    require(bounds.same(result, json.loads(REPORT.read_bytes())), "R51 damage replay")
    for key, row in result["contrasts"].items():
        print("PASS", args.stage, key, row["harmed_large"], row["signed_equal_price"])
