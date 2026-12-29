"""Read only public directory titles for the next candidate. No pixel data, no model calls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.request import urlopen

REPORT = Path(__file__).resolve().parents[2] / "results/round51/inventory.json"
# Subfolders of the public release linked by https://github.com/PalmCityDataset/palmcity
FOLDERS = {
    "train_rgb": "1mccXXUCTJwv2atu0J1JEUnwjp-Hoi5mM",
    "train_gt": "1S7OwmI3Hzk9cpCT7vmCZW7EQKNc2-jf1",
    "val_rgb": "1-9XLd18zyjR5n31f8aAWEcW0LrZ-XSLI",
    "val_gt": "1oj0UYEzAFnb63g2V0712vg1Rpf08q5E5",
    "val_cityscapes": "1r7em2HwzLdVtsuSEz859i0yHt_9iT8Gg",
    "test_rgb": "1xv89PJq-TgpA_FeL77Oj66H9O7Ifz7aZ",
}
EXPECTED = {"train": 497, "val": 84, "test": 249}


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Directory(HTMLParser):
    def __init__(self):
        super().__init__()
        self.names = []
        self.active = False

    def handle_starttag(self, tag, attrs):
        if tag == "div" and "flip-entry-title" in dict(attrs).get("class", "").split():
            self.active = True

    def handle_data(self, text):
        if self.active and text.strip():
            self.names.append(text.strip())
            self.active = False


def listing(key):
    page = Directory()
    url = "https://drive.google.com/embeddedfolderview?id=" + FOLDERS[key]
    with urlopen(url, timeout=25) as response:
        require(response.info().get_content_type() == "text/html", "Unexpected directory response")
        page.feed(response.read().decode("utf-8"))
    page.close()
    suffix = "json" if key == "val_cityscapes" else "png"
    require(all(re.fullmatch(r"GS__[0-9]+[.]" + suffix, n) for n in page.names), "Unexpected entry " + key)
    return sorted(Path(n).stem for n in page.names)


def summarize(groups):
    require(groups.keys() == FOLDERS.keys(), "Folder drift")
    for key, names in groups.items():
        require(names == sorted(set(names)) and len(names) == EXPECTED[key.split("_")[0]]
                and all(re.fullmatch(r"GS__[0-9]+", n) for n in names), "Incomplete listing " + key)
    require(groups["train_rgb"] == groups["train_gt"], "Training stems differ")
    require(groups["val_rgb"] == groups["val_gt"] == groups["val_cityscapes"], "Validation stems differ")
    rgb = [set(groups[k + "_rgb"]) for k in EXPECTED]
    require(len(set.union(*rgb)) == sum(EXPECTED.values()), "Reused split identifiers")
    return dict(source="https://github.com/PalmCityDataset/palmcity",
                release="https://drive.google.com/drive/folders/1CKUzdQ8Tm74A6hHXWGd37NEI1JqTU7Jp",
                code=sha256(Path(__file__).read_bytes()).hexdigest(), counts=EXPECTED, folder_ids=FOLDERS,
                split_stem_overlap=0, unpaired_training=0, unpaired_validation=0,
                scope="Readiness check only. Public filename stems, no data contents. No proof of geographic "
                      "independence, label compatibility, file integrity or overlap with previous PIERS cohorts. "
                      "No test annotations requested, no new segmentation result.",
                stems=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("compute", "verify", "recheck"))
    args = parser.parse_args()
    if args.stage == "verify":
        result = summarize(json.loads(REPORT.read_bytes())["stems"])
    else:
        with ThreadPoolExecutor(max_workers=3) as pool:
            result = summarize(dict(zip(FOLDERS, pool.map(listing, FOLDERS), strict=True)))
    if args.stage == "compute":
        with REPORT.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, separators=(",", ":"))
            stream.write("\n")
    require(result == json.loads(REPORT.read_bytes()), "Inventory mismatch")
    print("PASS", args.stage, result["counts"], "public filenames only")
