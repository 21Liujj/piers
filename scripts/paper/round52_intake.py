"""PalmCity admission and overlap audit, without any model calls or location metadata export."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from round11_active import ROOT, digest, read, require
import round47_cvrg as r47

DATA = ROOT.parent / "data_extra/PalmCity"
PUBLIC = ROOT / "results/round52"
DESIGN = PUBLIC / "design.json"
REPORT = PUBLIC / "audit.json"
INVENTORY = ROOT / "results/round51/inventory.json"
DENSE = ROOT / "results/round44/joint_system/protocol.json"
WILD = ROOT / "results/round20/d18/protocol.json"
SIZE = (1024, 512)
IDS = [*range(13), 255]
CUTOFF = 0.90
ARCHIVES = {"dense": 100, "wild": 400, "cvrg": 76}


def files():
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in
            (Path(__file__).resolve(), Path(r47.__file__).resolve(), DESIGN, INVENTORY, DENSE, WILD, r47.REPORT)}


def plan():
    require(digest(INVENTORY) == "33d4c9c6e17d14888e69eb339260a4698060cc6fb3d25b409046317208727798",
            "Different PalmCity inventory")
    spec, stems = read(DESIGN), read(INVENTORY)["stems"]
    require(spec["val"] == stems["val_rgb"] == stems["val_gt"] and len(set(spec["val"])) == 84,
            "Official validation membership")
    require(0 < len(spec["train"]) == len(set(spec["train"])) and set(spec["train"]) <= set(stems["train_rgb"])
            and stems["train_rgb"] == stems["train_gt"] and not set(spec["train"]) & set(spec["val"]),
            "Training example membership")
    require(len(spec["lut"]) == 32 and all(type(c) is int and c in IDS for c in spec["lut"]), "Label mapping")
    return spec


def label(path):
    with Image.open(path) as image:
        require(image.format == "PNG" and image.mode == "L" and image.size == SIZE, "Label encoding " + path.name)
        data = np.array(image)
    require(data.dtype == np.uint8 and data.max() < 32, "Unexpected native mask ID in " + path.name)
    return data


def truth(key):
    """Native mapped PalmCity IDs. The training probe stays outside validation."""
    spec = plan()
    require(key in spec["val"] or key in spec["train"], "Unknown PalmCity key")
    split = "val" if key in spec["val"] else "train"
    return np.asarray(spec["lut"], dtype=np.uint8)[label(DATA / "gt" / split / (key + ".png"))]


def mapped(raw_counts, lut):
    output = {str(c): 0 for c in IDS}
    for count, target in zip(raw_counts, lut, strict=True):
        output[str(target)] += count
    return output


def inspect_palm(job):
    data, split, key, lut = job
    path = data / "images" / split / (key + ".png")
    mask = data / "gt" / split / (key + ".png")
    with Image.open(path) as image:
        require(image.format == "PNG" and image.size == SIZE and image.mode in ("RGB", "RGBA"),
                "RGB encoding " + key)
        if image.mode == "RGBA":
            require(image.getchannel("A").getextrema() == (255, 255), "Transparent image " + key)
        gps = 34853 in image.getexif()
        rgb = image.convert("RGB")
        decoded = sha256(rgb.tobytes()).hexdigest()
        full, band = r47.signature(rgb), r47.signature(rgb, True)
    counts = np.bincount(label(mask).ravel(), minlength=32).tolist()
    record = dict(key=key, rgb=digest(path), gt=digest(mask), decoded_rgb=decoded, gps=gps,
                  native_wh=list(SIZE), raw_counts=counts, pixel_counts=mapped(counts, lut))
    return record, (key, decoded, full, band)


def historical(history, name):
    if name == "dense":
        root = history / "data/DensePASS/leftImg8bit/val"
        rows = {v["rgb"]: (v["key"], None) for v in read(DENSE)["inputs"] if v["part"] == "dense"}
    elif name == "wild":
        root = history / "data_extra/WildPASS13/images"
        rows = {v["rgb"]: (v["key"], v["pixels"]) for v in read(WILD)["rows"]}
    else:
        root = history / "data_extra/CVRG-Pano/test/rgb"
        rows = {v["sha256"]["test/rgb"]: (Path(v["name"]).stem, v["decoded_rgb"])
                for v in read(r47.REPORT)["records"]}
    paths = sorted(root.rglob("*.png"))
    require(len(paths) == len(rows) == ARCHIVES[name], "Historical file count " + name)
    return [(path, name, rows) for path in paths]


def inspect_old(job):
    path, name, rows = job
    rgb = digest(path)
    require(rgb in rows, "Unrecognized historical RGB in " + name)
    key, expected = rows[rgb]
    size, decoded, _, full, band = r47.inspect_image(path)
    require(size == ((1664, 832) if name == "cvrg" else (2048, 400)), "Historical size " + name)
    require(expected is None or decoded == expected, "Historical pixel hash " + name)
    return name + "/" + key, decoded, full, band


def screen(query, blocks, same=False):
    """Keep only one small batch of historical image signatures at a time."""
    seen, exact = set(), []
    full = dict(max_correlation=-1.0, review_pairs=[])
    band = dict(max_correlation=-1.0, review_pairs=[])
    for block in blocks:
        for j, (key, decoded, _, _) in enumerate(block):
            require(key not in seen, "Repeated candidate " + key)
            seen.add(key)
            for other, sample, _, _ in (query[:j] if same else query):
                if decoded == sample:
                    exact.append([other, key])
        for index, result in ((2, full), (3, band)):
            lhs = [(v[0], v[index]) for v in query]
            rhs = [(v[0], v[index]) for v in block]
            match = r47.nearest(lhs, rhs, same, CUTOFF)
            result["max_correlation"] = max(result["max_correlation"], match["max_correlation"])
            result["review_pairs"].extend(match["review_pairs"])
    n = len(seen)
    require(not same or n == len(query), "Invalid within-set comparison")
    return dict(reference_images=n, pairs=n * (n - 1) // 2 if same else n * len(query),
                exact_pairs=exact, full=full, band=band)


def summary(records, lut):
    raw = np.zeros(32, dtype=np.int64)
    coverage = {str(c): 0 for c in IDS}
    for row in records:
        require(set(row) == {"key", "rgb", "gt", "decoded_rgb", "gps", "native_wh", "raw_counts", "pixel_counts"}
                and all(re.fullmatch(r"[a-f0-9]{64}", row[k]) for k in ("rgb", "gt", "decoded_rgb"))
                and type(row["gps"]) is bool and row["native_wh"] == list(SIZE), "Record metadata")
        counts = row["raw_counts"]
        require(len(counts) == 32 and all(type(v) is int and v >= 0 for v in counts)
                and sum(counts) == SIZE[0] * SIZE[1] and mapped(counts, lut) == row["pixel_counts"],
                "Label counts " + row["key"])
        raw += counts
        for c, area in row["pixel_counts"].items():
            coverage[c] += int(area > 0)
    pixels = mapped(raw.tolist(), lut)
    valid = int(raw.sum()) - pixels["255"]
    return dict(images=len(records), gps_images=sum(row["gps"] for row in records), raw_counts=raw.tolist(),
                pixel_counts=pixels, valid=valid, ignored=pixels["255"], images_per_class=coverage)


def audit(data, history, workers):
    spec = plan()
    require(1 <= workers <= 8, "Use 1 to 8 CPU readers")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        samples = {}
        for split in ("train", "val"):
            for sub in ("images", "gt"):
                names = {p.stem for p in (data / sub / split).glob("*.png")}
                keys = set(spec[split])
                require(keys == names if split == "val" else keys <= names, "Membership " + sub + "/" + split)
            jobs = [(data, split, key, spec["lut"]) for key in spec[split]]
            samples[split] = list(pool.map(inspect_palm, jobs))
        train, train_signatures = zip(*samples["train"], strict=True)
        val, query = zip(*samples["val"], strict=True)
        checks = dict(within=screen(query, [query], True), train=screen(query, [train_signatures]))
        for name in ARCHIVES:
            jobs = historical(history, name)
            batches = (list(pool.map(inspect_old, jobs[i:i + 16])) for i in range(0, len(jobs), 16))
            checks[name] = screen(query, batches)
    return dict(files=files(), records=list(val), train_records=list(train),
                validation=summary(val, spec["lut"]), training=summary(train, spec["lut"]), checks=checks,
                review_correlation=CUTOFF, history_images=sum(ARCHIVES.values()),
                scope="All 84 public PalmCity validation pairs. Training probes are kept separate. "
                "R47 decoded RGB equality and maximum correlation over 128 yaw offsets on full and central bands. "
                "Flagged pairs require review. No automatic exclusion. GPS records EXIF field presence only. "
                "No geographic or sequence independence claim. No model inference.")


def validate(result):
    spec = plan()
    require(result["files"] == files() and result["review_correlation"] == CUTOFF
            and result["history_images"] == sum(ARCHIVES.values()), "Intake provenance")
    for split, key, total in (("val", "records", "validation"), ("train", "train_records", "training")):
        records = result[key]
        require([r["key"] for r in records] == spec[split] and result[total] == summary(records, spec["lut"]),
                "Sample or count drift " + split)
    expected = dict(within=84, train=len(spec["train"]), **ARCHIVES)
    require(result["checks"].keys() == expected.keys(), "Screening sets")
    for tag, n in expected.items():
        group = result["checks"][tag]
        require(group["reference_images"] == n and group["pairs"] == (n * (n - 1) // 2 if tag == "within" else n * 84),
                "Screening pair count " + tag)
        for mode in ("full", "band"):
            item = group[mode]
            require(-1 <= item["max_correlation"] <= 1 and all(CUTOFF <= val <= item["max_correlation"]
                    for _, _, val in item["review_pairs"]), "Correlation drift")
    v = result["validation"]
    print("PASS PalmCity validation", v["images"], "valid", v["valid"], "ignored", v["ignored"],
          "GPS fields", v["gps_images"], "independent sites unresolved")
    for key, block in result["checks"].items():
        print(key, "exact", len(block["exact_pairs"]), "full/band",
              *[(block[m]["max_correlation"], len(block[m]["review_pairs"])) for m in ("full", "band")])


def verify():
    result = read(REPORT)
    validate(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["compute", "audit", "verify", "recheck"])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--history", type=Path, default=ROOT.parent)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.stage == "verify":
        verify()
    else:
        require(args.stage == "recheck" or not REPORT.exists(), "Existing audit")
        result = audit(args.data, args.history, args.workers)
        validate(result)
        if args.stage == "recheck":
            require(result == read(REPORT), "Audit changed")
        else:
            REPORT.parent.mkdir(parents=True, exist_ok=True)
            with REPORT.open("x", encoding="utf-8", newline="\n") as stream:
                json.dump(result, stream, separators=(",", ":"), allow_nan=False)
                stream.write("\n")
