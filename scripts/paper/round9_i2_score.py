"""Score only frozen R9 memory outputs and the paired, unmodified R8 baselines."""
from pathlib import Path

from round9_i2 import ROOT, SYN, STEP, inputs, np, Image, read, save, sha, trace_summary
from round7_allocation import iou
from round7_syn_score import scorer_index

MATCH = ROOT / "runs/round8/matched"
NATIVE = np.arange(1024) * 400 // 1024


def verify(out):
    proto = read(out / "protocol.json")
    lock = read(out / "frozen.json")
    if (sha(out / "protocol.json") != lock["protocol"] or proto["pilot"]
            or proto["code"] != sha(Path(__file__).with_name("round9_i2.py"))
            or proto["controls"] != sha(Path(__file__).with_name("study_controls.py"))
            or proto["engine"] != sha(ROOT / "scripts/piers/full_model_semantic.py")
            or proto["decisions"] != sha(SYN / "decisions.json") or proto["rows"] != inputs()):
        raise ValueError("Require the complete, unchanged 80-route study")
    records = {(r["image"], r["arm"]): r["audit"] for r in lock["records"]}
    expected = {(r["image"], a) for r in proto["rows"] for a in proto["arms"]}
    if len(records) != len(lock["records"]) or records.keys() != expected:
        raise ValueError("Missing or duplicate predictions")
    diagnostics = {a: [] for a in proto["arms"]}
    for r in proto["rows"]:
        for a in proto["arms"]:
            k = r["image"]
            path = out / a / (k + ".npz")
            log = path.with_suffix(".json")
            audit = read(log)
            t, m = audit["trace"], audit["memory_audit"]
            if (sha(log) != records[k, a] or audit["sha"] != sha(path)
                    or audit["arm"] != a or audit["image"] != k or audit["rgb"] != r["rgb"]
                    or audit["checkpoint_sha256"] != r["checkpoint"] or audit["weights_updated"]
                    or audit["ground_truth_reads"] or audit["forward_calls"] != 18 or audit["I3_budget"]
                    or m["calls"] != 72 or m["fallbacks"] or m["max_tokens"] != STEP
                    or t["tokens"] != [STEP] * 16 or t["total"] != 9216 or t["peak"] != STEP
                    or t["forwards"] != list(range(9)) * 2 or not t["verified_features_and_positions"]
                    or t["quotas"] != proto["quotas"][a]):
                raise ValueError(f"Invalid inference for {a}/{k}")
            with np.load(path, allow_pickle=False) as f:
                measured = trace_summary(f["indices"], a)
            if any(t[name] != value for name, value in measured.items()):
                raise ValueError("Selection trace changed")
            diagnostics[a].append([sum(t["duplicate_cells"]), sum(t["repeated_indices"]),
                                   t["distinct_indices"]])
    return proto, {a: np.asarray(v) for a, v in diagnostics.items()}


def confusion(pred, y, valid):
    if pred.shape != (400, 2048) or pred.dtype != np.uint8 or pred.max() >= 13:
        raise ValueError("Invalid prediction")
    return np.bincount(13 * y + pred[NATIVE][valid], minlength=169)


def paired(out, proto):
    spec = read(SYN / "protocol.json")["rows"]
    refs, mapping, index_sha = scorer_index(spec)
    lut = np.full(256, 255, np.uint8)
    lut[:23] = mapping
    routes = {r["image_id"]: r["route"] for r in spec}
    old = {r["image"]: r for r in read(SYN / "decisions.json")["records"]}
    dense = {r["key"]: r for r in read(MATCH / "frozen.json")["records"]}
    keys = [r["image"] for r in proto["rows"]]
    with np.load(MATCH / "syn.npz", allow_pickle=False) as f:
        if len(f["ids"]) != 80 or set(f["ids"]) != set(keys) or f["hist"].shape != (80, 2, 169):
            raise ValueError("Mismatched reference cohort")
        reference = dict(zip(f["ids"], f["hist"]))
    h = {a: [] for a in ["dense", "1024", *proto["arms"]]}
    for row in proto["rows"]:
        k = row["image"]
        path = ROOT.parent / "data" / refs[k]["GT"]["path"]
        file1, file2 = MATCH / (k + ".png"), SYN / (k + ".npz")
        if (routes[k] != row["route"] or sha(path) != refs[k]["GT_sha256"]
                or sha(file1) != dense[k]["sha"] or sha(file2) != old[k]["sha"]
                or row["rgb"] != dense[k]["input_sha"] or row["checkpoint"] != dense[k]["checkpoint"]):
            raise ValueError(f"Reference changed for {k}")
        with Image.open(path) as im:
            raw = np.array(im)
        if raw.shape != (1024, 2048) or not np.isin(raw, [*range(23), 255]).all():
            raise ValueError("Unrecognized SynPASS labels")
        gt = lut[raw]
        valid = gt != 255
        y = gt[valid].astype(np.int32)
        with Image.open(file1) as im:
            h["dense"].append(confusion(np.asarray(im), y, valid))
        with np.load(file2, allow_pickle=False) as f:
            h["1024"].append(confusion(f["base"], y, valid))
        if not np.array_equal(reference[k], [h["dense"][-1], h["1024"][-1]]):
            raise ValueError(f"Failed to reproduce paired R8 confusion for {k}")
        for a in proto["arms"]:
            with np.load(out / a / (k + ".npz"), allow_pickle=False) as f:
                h[a].append(confusion(f["base"], y, valid))
    return {a: np.stack(v) for a, v in h.items()}, mapping, index_sha


def ci(v):
    return [float(v[0]), *np.quantile(v[1:], [.025, .975]).tolist()]


def summarize(proto, h, diagnostics):
    rows, arms = proto["rows"], proto["arms"]
    pairs = [(a, ref) for a in arms for ref in ("1024", "dense")]
    if len(arms) > 1:
        pairs.append((arms[1], arms[0]))
    # Exactly one frame per route was verified in inputs(). Resample routes
    # jointly across arms. Use independent draws for the two disjoint strata.
    rng = np.random.default_rng(proto["seed"])
    scores, draws = {}, {}
    for group in ("full", "high", "low"):
        take = np.array([group == "full" or row["texture"] == group for row in rows])
        n = int(take.sum())
        if n != (80 if group == "full" else 40):
            raise ValueError("Unexpected stratum size")
        w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), proto["bootstrap"])])
        values = {a: iou(w @ block[take]) for a, block in h.items()}
        draws[group] = {a + "-" + b: values[a] - values[b] for a, b in pairs}
        mechanisms = {}
        for a, counts in diagnostics.items():
            cols = ("same_step_duplicate_ERP", "across_steps_same_index", "unique_source_indices")
            mechanisms[a] = dict(zip(cols, counts[take].mean(axis=0).tolist()))
        scores[group] = dict(routes=n, mIoU={a: float(v[0]) for a, v in values.items()},
                             delta_pp={k: ci(v) for k, v in draws[group].items()},
                             mean_counts=mechanisms)
    scores["high_minus_low_delta_pp"] = {
        k: ci(v - draws["low"][k]) for k, v in draws["high"].items()}
    return scores


def score(out):
    proto, diagnostics = verify(out)
    h, mapping, index_sha = paired(out, proto)
    scores = summarize(proto, h, diagnostics)
    rows = proto["rows"]
    with (out / "paired.npz").open("xb") as f:
        np.savez_compressed(f, ids=[r["image"] for r in rows], groups=[r["route"] for r in rows],
                            texture=[r["texture"] for r in rows], gradient=[r["gradient"] for r in rows],
                            **h, **{"counts_" + a: v for a, v in diagnostics.items()})
    save(out / "metrics.json", dict(
        **scores, primary=proto["primary"], secondary=proto["secondary"], data="SynPASS13, historical 80",
        bootstraps=proto["bootstrap"], seed=proto["seed"], unit="route",
        interval="Paired [estimate, p2.5, p97.5] in pp. Fixed strata, pointwise, no multiplicity correction.",
        score="Pooled native confusion, fixed 13 classes, IoU=0 when union=0",
        count_columns=["same_step_duplicate_ERP", "across_steps_same_index", "unique_source_indices"],
        baseline="R8 matched dense and class_aware 1024. Every image confusion reproduced.",
        tokens=9216, peak=576, physical_forwards=18 * len(rows) * len(proto["arms"]),
        code=sha(Path(__file__)), inference=sha(out / "frozen.json"), index=index_sha, mapping=mapping,
        paired=sha(out / "paired.npz"), reference=sha(MATCH / "syn.npz")))
    for name, result in scores.items():
        print(name, result, flush=True)
