"""R47 CVRG-Pano intake. Inspect encoding and overlap, never score a model."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from round11_active import ROOT, digest, read, require

PUBLIC = ROOT / "results/round47/cvrg_intake"
DESIGN = PUBLIC / "design.json"
REPORT = PUBLIC / "audit.json"
MAPPING = ROOT / "configs/piers/cvrg_pano_candidate.json"
TASKS = ROOT / "configs/piers/paper20261109/tasks.json"
DIRS = ("test/rgb", "test/mask", "all-rgb", "all-rgb-masks")


def palette(folder, spec):
    config = read(MAPPING)
    require(config["reference_task"] == "paper20261109/tasks.json#densepass13", "Task drift")
    labels = folder / "labelmap.txt"
    require(digest(labels) == spec["palette_sha256"], "Different public palette")
    rows = {}
    for line in labels.read_text(encoding="utf-8-sig").splitlines():
        if line and not line.startswith("#"):
            name, rgb, *_ = line.split(":")
            require(name not in rows, "Repeated label")
            rows[name] = list(map(int, rgb.split(",")))
    expected = read(TASKS)["densepass13"]["classes"]
    require(len(rows) == len(config["rows"]) == 21 and len(expected) == 13, "Label count")
    lookup = {}
    for name, color, target in config["rows"]:
        require(rows[name] == color and len(color) == 3 and all(0 <= v < 256 for v in color),
                "Palette mismatch: " + name)
        if name in spec["ignored"]:
            require(target == 255, name)
        elif name in spec["vehicles"]:
            require(target == 12, name)
        else:
            require(0 <= target < 12 and expected[target] == name, name)
        code = (color[0] << 16) | (color[1] << 8) | color[2]
        lookup[code] = (name, target)
    require(len(lookup) == 21 and {target for _, target in lookup.values()} == set(range(13)) | {255},
            "Ambiguous or incomplete palette")
    return lookup


def signature(image, center=False):
    # Remove the mean of each latitude row so a shared sky band alone cannot match two images.
    if center:
        width, height = image.size
        band = round(width * 400 / 2048)
        top = (height - band) // 2
        image = image.crop((0, top, width, top + band))
    grid = np.asarray(image.convert("L").resize((128, 32), Image.Resampling.BOX), dtype=float)
    grid -= grid.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(grid)
    require(norm > 0, "Uninformative panorama")
    return np.fft.rfft(grid / norm, axis=1)


def inspect_image(path):
    with Image.open(path) as image:
        require(image.format == "PNG", str(path))
        has_gps = bool(image.getexif().get(34853))
        rgb = image.convert("RGB")
        pixel_hash = sha256(rgb.tobytes()).hexdigest()
        return rgb.size, pixel_hash, has_gps, signature(rgb), signature(rgb, True)


def mask_counts(paths, size, lookup):
    with Image.open(paths["test/mask"]) as coarse, Image.open(paths["all-rgb-masks"]) as fine:
        require(coarse.mode == "L" and fine.mode == "RGB", "Unexpected mask types")
        require(coarse.size == fine.size == size, "Mask dimensions differ")
        rgb = np.asarray(fine, dtype=np.uint32)
        packed = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
        coarse_ids = np.asarray(coarse)
        require(coarse_ids.max() <= 7, "Unexpected coarse class")
        keys, counts = np.unique((packed << 8) | coarse_ids, return_counts=True)
    classes, coarse_table, unknown = Counter(), Counter(), Counter()
    for key, count in zip(keys.tolist(), counts.tolist(), strict=True):
        code, category = divmod(key, 256)
        if code not in lookup:
            unknown[f"{code:06x}"] += count
            continue
        name, target = lookup[code]
        classes[str(target)] += count
        coarse_table[(name, category)] += count
    require(sum(classes.values()) + sum(unknown.values()) == size[0] * size[1], "Pixel accounting")
    return classes, coarse_table, unknown


def nearest(left, right, same, cutoff):
    # One circular correlation per image pair, maximized over all 128 yaw offsets.
    right_fft = np.stack([item for _, item in right]).conj()
    maximum = -1.0
    flagged = []
    for i, (name, fft) in enumerate(left):
        start = i + 1 if same else 0
        if start >= len(right):
            break
        cross = np.einsum("ij,kij->kj", fft, right_fft[start:])
        scores = np.fft.irfft(cross, n=128, axis=1).max(axis=1)
        maximum = max(maximum, float(scores.max()))
        for index in np.flatnonzero(scores >= cutoff):
            flagged.append([name, right[start + index][0], round(float(scores[index]), 6)])
    return {"max_correlation": round(maximum, 6), "review_pairs": flagged}


def audit(folder, history, spec):
    lookup = palette(folder, spec)
    names = [f"img-{index}.png" for index in spec["test_ids"]]
    require(len(set(names)) == len(names) == 76, "Test membership")
    for sub in DIRS:
        observed = {file.name for file in (folder / sub).glob("*.png")}
        required = set(names)
        valid = required == observed if sub.startswith("test/") else required <= observed
        require(valid, "Missing or unexpected members: " + sub)

    records, full, band = [], [], []
    colors, unknown, counts = Counter(), Counter(), Counter()
    for name in names:
        paths = {sub: folder / sub / name for sub in DIRS}
        hashes = {sub: digest(path) for sub, path in paths.items()}
        require(hashes["test/rgb"] == hashes["all-rgb"], "RGB copy differs: " + name)
        size, rgb_hash, gps, fft, center = inspect_image(paths["test/rgb"])
        require(list(size) == spec["native_wh"], "Unexpected geometry: " + name)
        masses, votes, missing = mask_counts(paths, size, lookup)
        colors.update(votes)
        unknown.update(missing)
        counts.update(masses)
        full.append((name, fft))
        band.append((name, center))
        records.append(dict(name=name, sha256=hashes, decoded_rgb=rgb_hash, gps=gps,
                            pixel_counts=dict(masses), unrecognized=sum(missing.values())))

    archives = [("dense", history / "data/DensePASS/leftImg8bit/val", 100),
                ("wild", history / "data_extra/WildPASS13/images", 400)]
    previous, old_hashes = [], set()
    for dataset, root, expected in archives:
        files = sorted(root.rglob("*.png"))
        require(len(files) == expected, "Historical image count: " + dataset)
        with ThreadPoolExecutor(max_workers=6) as pool:
            for path, (size, pixel_hash, _, fft, _) in zip(files, pool.map(inspect_image, files), strict=True):
                require(size == (2048, 400), "Historical dimensions")
                old_hashes.add(pixel_hash)
                previous.append((dataset + "/" + path.name, fft))

    cutoff = spec["review_correlation"]
    signatures = [item["decoded_rgb"] for item in records]
    mismatches = {f"{name}/{coarse}": n for (name, coarse), n in colors.items()
                  if name not in spec["coarse_groups"][coarse]}
    return dict(design=digest(DESIGN), script=digest(Path(__file__)), mapping=digest(MAPPING),
                tasks=digest(TASKS), records=records, unknown_rgb=dict(unknown),
                coarse_mismatches=mismatches, pixel_counts=dict(counts),
                source_coverage={name: sum(n for (label, _), n in colors.items() if label == name)
                                 for name, _ in lookup.values()},
                repeated_rgb=len(signatures) - len(set(signatures)),
                historical_exact_matches=len(set(signatures) & old_hashes),
                gps_images=sum(item["gps"] for item in records), historical_images=len(previous),
                within=nearest(full, full, True, cutoff), within_band=nearest(band, band, True, cutoff),
                historical=nearest(full, previous, False, cutoff),
                historical_band=nearest(band, previous, False, cutoff))


def validate(result):
    for key, file in (("design", DESIGN), ("script", Path(__file__)), ("mapping", MAPPING), ("tasks", TASKS)):
        require(result[key] == digest(file), "Drift: " + key)
    spec = read(DESIGN)
    require([r["name"] for r in result["records"]] == [f"img-{i}.png" for i in spec["test_ids"]], "Members")
    totals = Counter()
    pixels = int(np.prod(spec["native_wh"]))
    for row in result["records"]:
        require(row["sha256"]["test/rgb"] == row["sha256"]["all-rgb"], "Pairing")
        require(sum(row["pixel_counts"].values()) + row["unrecognized"] == pixels, "Per-image counts")
        totals.update(row["pixel_counts"])
    require(dict(totals) == result["pixel_counts"] and sum(result["unknown_rgb"].values()) +
            sum(totals.values()) == pixels * len(result["records"]), "Total counts")
    print("PASS intake ledger", len(result["records"]), "images; ignored", totals["255"],
          "unknown", sum(result["unknown_rgb"].values()), "coarse disagreements",
          sum(result["coarse_mismatches"].values()), "independent location count unresolved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["audit", "verify", "recheck"])
    parser.add_argument("--data", type=Path, default=ROOT.parent / "data_extra/CVRG-Pano")
    parser.add_argument("--history", type=Path, default=ROOT.parent)
    args = parser.parse_args()
    if args.stage == "verify":
        validate(read(REPORT))
    else:
        result = audit(args.data, args.history, read(DESIGN))
        validate(result)
        if args.stage == "recheck":
            require(result == read(REPORT), "Audit changed")
        else:
            with REPORT.open("x", encoding="utf-8") as output:
                json.dump(result, output, indent=2, allow_nan=False)
                output.write("\n")
