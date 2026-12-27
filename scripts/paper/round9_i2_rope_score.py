"""Verify the isolated memory RoPE path, then reconstruct every matched R8 confusion."""
from pathlib import Path
from PIL import Image

from round9_i2_rope import (ROOT, MATCH, DENSE, SYN, TOKENS, rows_for, validate_indices,
                            read, save, sha, np)
from round7_allocation import iou
from round7_syn_score import scorer_index


def verify(out):
    lock = read(out / "frozen.json")
    proto = read(out / "protocol.json")
    if (proto["pilot"] or lock["protocol"] != sha(out / "protocol.json")
            or proto["code"] != sha(Path(__file__).with_name("round9_i2_rope.py"))
            or proto["runner"] != sha(Path(__file__).with_name("round6_vision.py"))
            or proto["engine"] != sha(ROOT / "scripts/piers/full_model_semantic.py")
            or proto["matched"] != sha(MATCH / "frozen.json")
            or proto["rows"] != sum([rows_for(p) for p in proto["profiles"]], [])):
        raise ValueError("Frozen cohort or code changed")
    meta = {r["key"]: r["audit"] for r in lock["records"]}
    if len(meta) != len(lock["records"]) or meta.keys() != {r["key"] for r in proto["rows"]}:
        raise ValueError("Missing or duplicate inference records")
    sources, checks = [], 0
    for r in proto["rows"]:
        k = r["key"]
        path = out / (k + ".json")
        audit = read(path)
        t, m = audit["trace"], audit["memory_audit"]
        pred = out / (k + ".npz")
        if (sha(path) != meta[k] or sha(pred) != audit["prediction"] or audit["key"] != k
                or audit["rgb"] != r["rgb"] or audit["checkpoint_sha256"] != r["checkpoint"]
                or audit["weights_updated"] or audit["ground_truth_reads"] or audit["I3_budget"]
                or audit["forward_calls"] != 18 or m["calls"] != 16 or m["max_tokens"] != 1024
                or m["fallbacks"] or t["tokens"] != TOKENS or t["reads"] != 72 or t["forwards"] != 18
                or t["layers"] != [[0, 1, 2, 3]] * 16 or t["dense_checks"] not in (0, 16)
                or not t["gathered_features_positions_verified"]):
            raise ValueError(f"Unexpected inference: {k}")
        with np.load(pred, allow_pickle=False) as f:
            validate_indices(f["indices"])
        sources.append(t["implementation"])
        checks += t["dense_checks"]
    if checks != 16 * proto["workers"] or any(s != sources[0] for s in sources):
        raise ValueError("Inconsistent rotary implementation or missing reference checks")
    return proto, dict(implementation=sources[0], dense_rotation_checks=checks,
                       calls_per_image=64, tokens=TOKENS, reads_per_image=72,
                       forward_calls_per_image=18, total_tokens_per_image=sum(TOKENS))


def native_truth(profile, rows):
    if profile == "dense":
        from round6_joint_score import ground, label
        refs = ground("dense")
        if refs.keys() != {r["key"] for r in rows}:
            raise ValueError("Incorrect DensePASS cohort")
        return lambda k: label("dense", refs[k])
    spec = read(SYN / "protocol.json")["rows"]
    refs, mapping, _ = scorer_index(spec)
    groups = {r["image_id"]: r["route"] for r in spec}
    if groups != {r["key"]: r["group"] for r in rows}:
        raise ValueError("SynPASS group mismatch")
    lut = np.full(256, 255, np.uint8)
    lut[:23] = mapping

    def load(k):
        path = ROOT.parent / "data" / refs[k]["GT"]["path"]
        if sha(path) != refs[k]["GT_sha256"]:
            raise ValueError("Label changed")
        with Image.open(path) as im:
            raw = np.array(im)
        if raw.shape != (1024, 2048) or not np.isin(raw, [*range(23), 255]).all():
            raise ValueError("Invalid SynPASS labels")
        return lut[raw]

    return load


def collect(out, profile, rows):
    by_key = {r["key"]: r for r in rows}
    get_gt = native_truth(profile, rows)
    with np.load(MATCH / (profile + ".npz"), allow_pickle=False) as f:
        keys = f["ids"].tolist()
        reference = f["hist"]
    n = len(rows)
    if len(keys) != n or set(keys) != by_key.keys() or reference.shape != (n, 2, 169):
        raise ValueError("Unexpected R8 paired data")
    projection = np.arange(1024) * 400 // 1024 if profile == "syn" else np.arange(400)
    hist, changed = [], []
    for i, k in enumerate(keys):
        row = by_key[k]
        d = MATCH / (k + ".png")
        s = (DENSE if profile == "dense" else SYN) / (k + ".npz")
        if sha(d) != row["dense"] or sha(s) != row["sparse"]:
            raise ValueError(f"R8 baseline changed: {k}")
        with Image.open(d) as im, np.load(s) as orig, np.load(out / (k + ".npz")) as new:
            preds = [np.array(im), orig["base"], new["base"]]
        if any(x.shape != (400, 2048) or x.dtype != np.uint8 or x.max() >= 13 for x in preds):
            raise ValueError("Unexpected output shape or classes")
        gt = get_gt(k)
        valid = gt != 255
        y = 13 * gt[valid].astype(np.int32)
        hist.append([np.bincount(y + x[projection][valid], minlength=169) for x in preds])
        if not np.array_equal(hist[-1][:2], reference[i]):
            raise ValueError(f"Matched R8 confusion failed to replay: {k}")
        changed.append(int((preds[1] != preds[2]).sum()))
    groups = [by_key[k]["group"] for k in keys]
    if len(set(groups)) != n:
        raise ValueError("Resampling requires one image per group")
    return keys, groups, np.stack(hist), changed


def summarize(hist, proto):
    n = len(hist)
    rng = np.random.default_rng(proto["seed"])
    w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), proto["bootstrap"])])
    vals = {a: iou(w @ hist[:, i]) for i, a in enumerate(["dense", "1024", "indexed"])}
    contrasts = {}
    for a, b in (("indexed", "1024"), ("indexed", "dense"), ("1024", "dense")):
        delta = vals[a] - vals[b]
        contrasts[a + "-" + b] = [float(delta[0]), *np.quantile(delta[1:], [.025, .975]).tolist()]
    return dict(groups=n, images=n, mIoU={k: float(v[0]) for k, v in vals.items()}, delta_pp=contrasts)


def score(out):
    proto, audit = verify(out)
    result = dict(code=sha(Path(__file__)), inference=sha(out / "frozen.json"), audit=audit,
                  primary=proto["primary"], secondary=proto["secondary"], method=proto["method"],
                  seed=proto["seed"], bootstrap=proto["bootstrap"],
                  interval="Paired [estimate, p2.5, p97.5], pointwise percentage points, fixed 13 classes",
                  hist_order=["dense", "1024", "indexed"])
    for profile in proto["profiles"]:
        rows = [r for r in proto["rows"] if r["profile"] == profile]
        keys, groups, hist, changed = collect(out, profile, rows)
        summary = summarize(hist, proto)
        path = out / (profile + "_paired.npz")
        with path.open("xb") as f:
            np.savez_compressed(f, ids=keys, groups=groups, hist=hist, changed_400x2048=changed)
        summary.update(paired=sha(path), reference=sha(MATCH / (profile + ".npz")),
                       changed_images=int(np.count_nonzero(changed)), changed_pixels=sum(changed),
                       unit="route" if profile == "syn" else "image")
        result[profile] = summary
        print(profile, summary, flush=True)
    save(out / "metrics.json", result)
