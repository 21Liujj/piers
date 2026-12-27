"""Offline R9 count replay. Usage: python scripts/paper/round9_verify.py results/round9

Only NumPy and the standard library are needed. The release includes grouped
confusions and manifests, not raw RGBs, prediction masks or the training data.
"""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

TOKENS = list(range(128, 1025, 128)) * 2
OLD = "base legacy equal center cosine constant geometry learned switch".split()
HEADS = "base_fit center_fit equal_fit paired_fit".split()
REGIONS = ["full", "seam128", "core32", "high_tv_seam128"]
COUNTS = ["same_step_duplicate_ERP", "across_steps_same_index", "unique_source_indices"]
N = {"fit": 86, "syn": 80, "dense": 100, "repeat": 80}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    data = path.read_bytes()
    if path.suffix in (".json", ".py"):
        data = data.replace(b"\r\n", b"\n")
    return sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def same(actual, expected, where):
    check(np.array_equal(actual, expected), where)


def close(actual, expected, where, tol=1e-9):
    check(np.shape(actual) == np.shape(expected) and
          np.allclose(actual, expected, rtol=0, atol=tol), where)


def valid_hash(x):
    return bool(re.fullmatch("[a-f0-9]{64}", x))


def source(name, expected):
    path = Path(__file__).with_name("round9_" + name + ".py")
    check(digest(path) == expected, "Changed source " + name)


def sharded(rows, n):
    return [r for i in range(n) for r in rows[i::n]]


def draws(n, rng):
    return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), 10000)])


@lru_cache(None)
def weights(n):
    return draws(n, np.random.default_rng(1234))


def replay(h, arms, w):
    """Pool per-class intersections and unions, the 26 sufficient counts per row."""
    n, a = len(h), len(arms)
    check(h.shape == (n, a, 169) and h.dtype.kind in "iu" and h.min() >= 0, "Malformed confusion")
    cm = h.reshape(n, a, 13, 13)
    truth = cm.sum(3)
    check(np.all(truth == truth[:, :1]) and np.all(truth.sum(2) > 0), "Unpaired class masses")
    hits = np.diagonal(cm, axis1=2, axis2=3)
    union = truth + cm.sum(2) - hits
    pooled = (w @ np.stack([hits, union], axis=2).reshape(n, -1)).reshape(len(w), a, 2, 13)
    v = 100 * (pooled[:, :, 0] / pooled[:, :, 1].clip(1)).mean(2)
    return dict(zip(arms, v.T))


def interval(x):
    return [float(x[0]), *np.quantile(x[1:], [.025, .975]).tolist()]


def compare(block, values, pairs, where, key="delta_pp"):
    check(block["mIoU"].keys() == values.keys(), where + " arms")
    for a, v in values.items():
        close(v[0], block["mIoU"][a], where + " " + a)
    diff = {a + "-" + b: values[a] - values[b] for a, b in pairs if a != b}
    check(block[key].keys() == diff.keys(), where + " contrasts")
    for name, d in diff.items():
        close(interval(d), block[key][name], where + " " + name)
    return diff


def show(name, values, diff, keys):
    print(name, "mIoU", " ".join(f"{k}={v[0]:.4f}" for k, v in values.items()))
    for k in keys:
        d, lo, hi = interval(diff[k])
        print(f"  {k} {d:+.4f} [{lo:+.4f}, {hi:+.4f}] pp")


def memory_files(folder):
    proto, lock, scores = [read(folder / (k + ".json")) for k in ("protocol", "frozen", "metrics")]
    source(folder.name, proto["code"])
    source(folder.name + "_score", scores["code"])
    check(lock["protocol"] == digest(folder / "protocol.json")
          and scores["inference"] == digest(folder / "frozen.json")
          and proto["primary"] == scores["primary"] and not proto["pilot"]
          and proto["forwards"] == 18 and proto["seed"] == scores["seed"] == 1234
          and proto["bootstrap"] == scores.get("bootstrap", scores.get("bootstraps")) == 10000,
          str(folder) + " protocol")
    records = lock["records"]
    check(len({r["audit"] for r in records}) == len(records)
          and all(valid_hash(r["audit"]) for r in records), "Invalid audit hashes")
    return proto, records, scores


def budget(folder):
    p, records, s = memory_files(folder)
    path = folder / "paired.npz"
    z = arrays(path)
    rows, arms = p["rows"], ["flat", "fresh"]
    check(s["paired"] == digest(path) and p["arms"] == arms and p["steps"] == 16
          and p["tokens"] == s["tokens"] == 9216 and p["peak"] == s["peak"] == 576
          and s["count_columns"] == COUNTS and s["physical_forwards"] == 160*18, "I2 protocol")
    cols = dict(ids="image", groups="route", texture="texture", gradient="gradient")
    for col, name in cols.items():
        same(z[col], [r[name] for r in rows], "I2 " + col)
    check(len(rows) == len(set(z["ids"])) == len(set(z["groups"])) == 80, "I2 cohort")
    order = np.lexsort((z["ids"], -z["gradient"]))
    same(z["texture"][order], ["high"]*40 + ["low"]*40, "I2 gradient ranking")
    check([(r["image"], r["arm"]) for r in records] ==
          [(r["image"], a) for r in sharded(rows, p["workers"]) for a in arms], "I2 record order")
    for a in arms:
        for i, quota in enumerate(p["quotas"][a]):
            f = i % 8 + 1
            extra = int(a == "fresh" and f > 1)
            q, rem = divmod(576, f + extra)
            expected = [q] * (f + extra - rem) + [q+1] * rem
            if extra:
                newest = expected.pop()
                expected[-1] += newest
            check(quota == expected, "I2 block quota")
        c = z["counts_" + a]
        check(len(p["quotas"][a]) == 16 and c.shape == (80, 3) and c.dtype.kind in "iu"
              and c.min() >= 0 and c.max() <= 9216 and np.all(c[:, 1:].sum(1) == 9216), "I2 counts")
    rng = np.random.default_rng(1234)
    report = {}
    names = ["dense", "1024", *arms]
    pairs = [(a, b) for a in arms for b in ("1024", "dense")] + [("fresh", "flat")]
    for group in ("full", "high", "low"):
        take = np.ones(80, bool) if group == "full" else z["texture"] == group
        n = int(take.sum())
        check(n == s[group]["routes"], "I2 strata size")
        vals = replay(np.stack([z[k][take] for k in names], 1), names, draws(n, rng))
        report[group] = compare(s[group], vals, pairs, "I2 " + group)
        show("I2 " + group, vals, report[group], ["flat-1024", "fresh-1024", "fresh-flat"])
        for a in arms:
            avg = z["counts_" + a][take].mean(0)
            close(avg, [s[group]["mean_counts"][a][k] for k in COUNTS], group + " " + a)
            print(f"  {a} ERP duplicates / rereads / distinct", *avg)
    for k, high in report["high"].items():
        close(interval(high - report["low"][k]), s["high_minus_low_delta_pp"][k], "I2 interaction " + k)
    return rows, z, s["reference"]


def rope(folder, prior):
    p, records, s = memory_files(folder)
    rows, audit = p["rows"], s["audit"]
    check(len(rows) == len({r["key"] for r in rows}) == 180
          and p["tokens"] == audit["tokens"] == TOKENS and audit["total_tokens_per_image"] == 9216
          and audit["calls_per_image"] == 64 and audit["reads_per_image"] == 72
          and audit["forward_calls_per_image"] == 18 and s["hist_order"] == ["dense", "1024", "indexed"],
          "RoPE manifest")
    check([r["key"] for r in records] == [r["key"] for r in sharded(rows, p["workers"])], "RoPE order")
    by_key = {r["key"]: r for r in rows}
    checked = 0
    for r in records:
        k = r["key"]
        check(bool(re.fullmatch(r"[\w-]+", k)), "Invalid key")
        path = folder / (k + ".json")
        check(digest(path) == r["audit"], "RoPE audit hash " + k)
        data = read(path)
        t, m = data["trace"], data["memory_audit"]
        check(data["key"] == k and data["rgb"] == by_key[k]["rgb"]
              and data["checkpoint_sha256"] == by_key[k]["checkpoint"]
              and not (data["ground_truth_reads"] or data["weights_updated"] or data["I3_budget"])
              and m["calls"] == 16 and m["fallbacks"] == 0 and m["max_tokens"] == 1024
              and m["configuration"]["mode"] == "class_aware" and t["tokens"] == TOKENS
              and t["reads"] == 72 and t["layers"] == [[0, 1, 2, 3]] * 16
              and t["forwards"] == data["forward_calls"] == 18 and t["dense_checks"] in (0, 16)
              and t["implementation"] == audit["implementation"] and t["gathered_features_positions_verified"],
              "RoPE trace " + k)
        checked += t["dense_checks"]
    check(checked == audit["dense_rotation_checks"] == 16*p["workers"], "RoPE dense rotation checks")
    print(f"RoPE verified {len(rows)} traces, {checked} dense rotation checks")
    for part in ("syn", "dense"):
        path = folder / (part + "_paired.npz")
        z, block = arrays(path), s[part]
        subset = [r for r in rows if r["profile"] == part]
        check(digest(path) == block["paired"] and block["images"] == block["groups"] == N[part]
              and len(subset) == len(set(z["groups"])) == N[part], part + " cohort")
        same(z["ids"], [r["key"] for r in subset], part + " IDs")
        same(z["groups"], [r["group"] for r in subset], part + " group order")
        changed = z["changed_400x2048"]
        check(changed.shape == (N[part],) and 0 <= changed.min() and changed.max() <= 400*2048
              and changed.sum() == block["changed_pixels"] and np.count_nonzero(changed) == block["changed_images"],
              part + " changed pixels")
        if part == "syn":
            old, base, ref = prior
            check([r["rgb"] for r in subset] == [r["rgb"] for r in old] and ref == block["reference"],
                  "I2 vs RoPE RGB mismatch")
            for k in ("ids", "groups"):
                same(z[k], base[k], "I2 shared " + k)
            same(z["hist"][:, :2], np.stack([base["dense"], base["1024"]], 1), "I2 shared baselines")
        r8 = folder.parents[1] / "thesis_20261227/round8/matched" / (part + ".npz")
        if r8.is_file():
            check(digest(r8) == block["reference"], "R8 reference hash")
            ref = arrays(r8)
            same(ref["ids"], z["ids"], "R8 order")
            same(ref["hist"], z["hist"][:, :2], "R8 per-image baseline " + part)
        vals = replay(z["hist"], s["hist_order"], weights(N[part]))
        pairs = [("indexed", "1024"), ("indexed", "dense"), ("1024", "dense")]
        diff = compare(block, vals, pairs, "RoPE " + part)
        show("RoPE " + part, vals, diff, ["indexed-1024", "indexed-dense"])
    return rows, z


def frame_rank(root, parts, historic):
    """Rebuild SHA-based selection from the original sample index if available."""
    index = root.parents[1] / "configs/piers/paper20261109/datasets/synpass_samples.json"
    old = root.parent / "thesis_20261227/round7/syn/protocol.json"
    if not (old.is_file() and index.is_file()):
        print("R7 or sample index absent. Skipping original source frame ranking.")
        return
    check(digest(index) == read(root / "i2/metrics.json")["index"], "SynPASS sample index")
    ref = read(old)
    check(set(ref["routes"]) == {r["route"] for r in parts["fit"]}, "R7 fit locations")
    samples = read(index)["samples"]
    by_id = {r["image_id"]: r for r in samples}
    by_route = {}
    for r in samples:
        by_route.setdefault(r["source"]["path"].split("/")[-2], []).append(r)
    excluded = {by_id[k]["canonical_pixel_sha256"] for k in ref["ids"] + [r["key"] for r in historic]}
    for group, prefix in ((parts["fit"] + parts["syn"], "PIERS/9/"), (parts["repeat"], "PIERS/9R/")):
        for r in group:
            pool = [v for v in by_route[r["route"]] if v["canonical_pixel_sha256"] not in excluded]
            first = min(pool, key=lambda v: sha256((prefix + v["source"]["path"]).encode()).digest())
            check(first["image_id"] == r["image_id"] and first["source"]["path"] == r["source"]
                  and first["source_sha256"] == r["source_sha256"]
                  and first["canonical_pixel_sha256"] == r["pixels"], "SHA frame selection " + r["route"])
        excluded.update(r["pixels"] for r in group)
    print("I3 verified 246 SHA-ranked SynPASS source frames")


def views(root, memory):
    all_rows = []
    ckpts = {r["checkpoint"] for r in memory}
    for name in ("views", "repeat"):
        path = root / name
        p, done = read(path / "protocol.json"), read(path / "complete.json")
        source(name, p["code"])
        check(digest(path / "protocol.json") == done["protocol"], name + " freeze")
        if name == "repeat":
            check(p["model"] == digest(root / "fusion/model.json") and p["worker"] == view_code,
                  "Repeat model or worker changed")
        else:
            view_code = p["code"]
            check(p["center"] == 1792 and p["primary_band"] == 128 and p["physical_calls"] == 19,
                  "View protocol")
        seq = sharded(p["rows"], p.get("workers", 8))
        check(len(done["records"]) == len(seq), name + " image count")
        for row, rec in zip(seq, done["records"]):
            check(rec["key"] == row["image_id"] and rec["rgb"] == row["input_sha256"]
                  and rec["calls"] == 19 and rec["tokens"] == TOKENS + [1024]
                  and valid_hash(rec["raw"]), name + " record or token order")
            ckpts.add(rec["ckpt"])
        all_rows.extend(p["rows"])
    parts = {k: [r for r in all_rows if r["part"] == k] for k in N}
    check(len(ckpts) == 1 and len({r["image_id"] for r in all_rows}) == len(all_rows) == 346
          and all(len(parts[k]) == len({r["route"] for r in parts[k]}) == N[k] for k in N),
          "Unexpected cohort sizes or duplicate frames")
    syn_frames = parts["fit"] + parts["syn"] + parts["repeat"]
    for field in ("source", "source_sha256", "pixels", "input_sha256"):
        check(len({r[field] for r in syn_frames}) == 246, "SynPASS duplicate " + field)
    routes = {k: [r["route"] for r in parts[k]] for k in N}
    check(routes["syn"] == routes["repeat"] == sorted(routes["syn"]) and
          not set(routes["fit"]).intersection(routes["syn"] + routes["dense"]), "Route overlap/order")
    historic = [r for r in memory if r["profile"] == "syn"]
    check(set(routes["syn"]) == {r["group"] for r in historic} and
          not {r["key"] for r in historic}.intersection(r["image_id"] for r in syn_frames) and
          not {r["rgb"] for r in historic}.intersection(r["input_sha256"] for r in syn_frames),
          "Unexpected R8 frame reuse")
    frame_rank(root, parts, historic)
    print("I3 verified 86 training routes, 80 distinct test routes, 80 new repeat frames on those routes")
    return parts, routes, [r for r in all_rows if r["part"] != "fit"]


def frozen_i3(root, routes, test):
    f, h = root / "fusion", root / "heads"
    design, proto = read(f / "design.json"), read(h / "protocol.json")
    model, heads = read(f / "model.json"), read(h / "models.json")
    source("fusion", design["code"])
    source("heads", proto["source"])
    check(design["source"] == digest(root / "views/complete.json") and design["code"] == proto["compiler"]
          and design["split"] == proto["routes"] == routes["fit"] and design["arms"] == OLD
          and model["design"] == digest(f / "design.json") and heads["protocol"] == digest(h / "protocol.json")
          and proto["heads"] == HEADS and proto["seeds"] == [1234, 2345, 3456], "I3 fitting protocol")
    files = heads["checksums"]
    check(set(files) == {f"{a}_{seed}.pt" for a in HEADS for seed in proto["seeds"]}
          and all(valid_hash(v) for v in files.values()), "I3 head manifest")
    if any((h / k).exists() for k in files):
        check(all(digest(h / k) == v for k, v in files.items()), "I3 head hashes")
        print("I3 verified all 12 head checkpoints")
    else:
        print("No .pt files distributed. Verified model manifest only.")
    counts = np.array(heads["counts"])
    check(counts.sum() == model["models"]["learned"]["sample_count"] <= 86*8192, "I3 training size")
    close(np.sqrt(np.median(counts) / counts.clip(1)).clip(.25, 4), heads["weights"], "I3 class weights", 1e-6)
    tv = {}
    high = {}
    for name, parts, key in (("fusion", ("dense", "syn"), "model"),
                             ("heads", ("dense", "syn", "repeat"), "models")):
        path = root / name
        lock = read(path / "frozen.json")
        records = lock["records"]
        check(lock[key] == digest(path / (key + ".json")) and
              [(r["key"], r["part"]) for r in records] ==
              [(r["image_id"], r["part"]) for r in test if r["part"] in parts], name + " freeze/order")
        for r in records:
            check(0 <= r["tv"] <= 1 and valid_hash(r["sha"])
                  and tv.setdefault(r["key"], r["tv"]) == r["tv"], name + " TV or hash")
        selected = []
        for part in parts:
            rank = sorted((r for r in records if r["part"] == part), key=lambda r: (-r["tv"], r["key"]))
            selected.extend(r["key"] for r in rank[:N[part]//2])
        check(selected == lock["high"], name + " high TV ranking")
        high[name] = selected
    return high


def seam(root, memory, dense):
    parts, routes, test = views(root, memory)
    high = frozen_i3(root, routes, test)
    scores = {name: read(root / name / "metrics.json") for name in ("heads", "fusion")}
    for part in ("dense", "syn", "repeat"):
        h = arrays(root / "heads" / (part + "_paired.npz"))
        ids = [r["image_id"] for r in parts[part]]
        for name in (["heads"] if part == "repeat" else ["heads", "fusion"]):
            z = h if name == "heads" else arrays(root / "fusion" / (part + "_paired.npz"))
            arms = OLD + HEADS if name == "heads" else OLD
            same(z["ids"], ids, name + " ID order")
            same(z["arms"], arms, name + " arm order")
            same(z["high"], np.isin(ids, high[name]), name + " TV mask")
            same(z["h"], h["h"][:, :len(arms)], part + " shared fusion counts")
        same(h["routes"], routes[part], part + " route order")
        if part == "dense":
            same(dense["ids"], ids, "I2/I3 DensePASS IDs")
            same(dense["hist"][:, 1], h["h"][:, 0, 0], "I2/I3 DensePASS baseline")
        data = h["h"]
        check(data.shape == (N[part], 13, 3, 169) and np.all(data[:, :, :-1] >= data[:, :, 1:]),
              part + " nested regions")
        for j, region in enumerate(REGIONS):
            block = data[:, :, j] if j < 3 else data[h["high"], :, 1]
            vals = replay(block, OLD + HEADS, weights(len(block)))
            for name in (["heads"] if part == "repeat" else ["heads", "fusion"]):
                rec = scores[name][part][region]
                check(rec["n"] == len(block), part + " size")
                targets = ["learned", "switch", *HEADS] if name == "heads" else OLD
                refs = (["legacy", "base", "cosine", "center", *HEADS[:3]] if name == "heads"
                        else ["base", "legacy", "equal", "cosine", "center", "geometry"])
                pairs = [(a, b) for a in targets for b in refs]
                subset = vals if name == "heads" else {a: vals[a] for a in OLD}
                diff = compare(rec, subset, pairs, name + "/" + part + "/" + region, "delta")
                if name == "heads" and region == "seam128":
                    show("I3 " + part + " seam128", vals, diff,
                         ["paired_fit-equal_fit", "paired_fit-base_fit", "learned-legacy", "learned-cosine"])


def circle(root):
    folder = root / "circle"
    base = root / "i2_rope"
    proto, lock, scores = [read(folder / (k + ".json")) for k in ("protocol", "frozen", "metrics")]
    check(lock["protocol"] == digest(folder / "protocol.json") and not proto["pilot"]
          and proto["rows"] == read(base / "protocol.json")["rows"]
          and proto["controls"] == digest(base / "metrics.json")
          and proto["arms"] == ["linear", "periodic"] and proto["tokens"] == TOKENS
          and proto["seed"] == 1234 and proto["bootstrap"] == 10000, "circle protocol")
    records = lock["records"]
    check(len(records) == 360 and {(r["key"], r["arm"]) for r in records}
          == {(r["key"], a) for r in proto["rows"] for a in proto["arms"]}
          and all(valid_hash(r["sha"]) and r["checks"] in (0, 16) for r in records)
          and sum(r["checks"] for r in records) == 32 * proto["workers"], "circle records")
    for part in ("syn", "dense"):
        path = folder / (part + "_paired.npz")
        z = arrays(path)
        ref = arrays(base / path.name)
        check(digest(path) == scores[part]["paired"] and scores[part]["n"] == N[part], part)
        for k in ("ids", "groups"):
            same(z[k], ref[k], "circle " + k)
        same(z["hist"][:, :3], ref["hist"], "circle controls")
        arms = ["dense", "1024", "indexed", "linear", "periodic"]
        same(z["arms"], arms, part + " order")
        values = replay(z["hist"], arms, weights(N[part]))
        pairs = [("periodic","linear"), ("linear","indexed"),
                 ("periodic","indexed"), ("periodic","1024")]
        diffs = compare(scores[part], values, pairs, "circle " + part)
        show("circle " + part, values, diffs, ["periodic-linear", "linear-indexed"])


def main(root):
    prior = budget(root / "i2")
    rows, dense = rope(root / "i2_rope", prior)
    circle(root)
    seam(root, rows, dense)
    print("PASS  R9 I2, indexed and panoramic RoPE, fusion and heads. Paired 95% intervals verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    main(parser.parse_args().results.resolve())
