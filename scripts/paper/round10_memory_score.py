"""Join frozen R10 histories with R9 counts. Replay with this script and a result directory."""
from pathlib import Path
import argparse

from round10_memory import ARMS, PAIRS, R9, ROOT, SCHEDULE, STEP, SYN, inputs, np, read, save, sha, sources
from round9_i2 import trace_summary
from round7_allocation import iou

OLD = ("dense", "1024", "flat", "fresh", "indexed")
MECHANISMS = ("flat", "fresh", *ARMS)
COLS = ("same_step_duplicate_ERP", "across_steps_same_index", "unique_source_indices")


def verify(out):
    proto, lock = read(out / "protocol.json"), read(out / "frozen.json")
    if (sha(out / "protocol.json") != lock["protocol"] or proto["pilot"]
            or proto["sources"] != sources() or proto["rows"] != inputs()
            or proto["engine"] != sha(ROOT / "scripts/piers/full_model_semantic.py")
            or proto["decisions"] != sha(SYN / "decisions.json")
            or proto["arms"] != list(ARMS) or proto["contrasts"] != [list(p) for p in PAIRS]):
        raise ValueError("Frozen protocol changed")
    records = {(r["image"], r["arm"]): r["audit"] for r in lock["records"]}
    expected = {(r["image"], a) for r in proto["rows"] for a in ARMS}
    if len(records) != len(lock["records"]) or records.keys() != expected:
        raise ValueError("Missing or duplicate predictions")
    diagnostics = {a: [] for a in ARMS}
    impl = read(R9.parent / "i2_rope/metrics.json")["audit"]["implementation"]
    checks = 0
    for j, row in enumerate(proto["rows"]):
        k = row["image"]
        for a in ARMS:
            pred = out / a / (k + ".npz")
            log = pred.with_suffix(".json")
            audit = read(log)
            t, m = audit["trace"], audit["memory_audit"]
            if (sha(log) != records[k,a] or audit["sha"] != sha(pred)
                    or audit["arm"] != a or audit["image"] != k or audit["rgb"] != row["rgb"]
                    or audit["checkpoint_sha256"] != row["checkpoint"] or audit["weights_updated"]
                    or audit["ground_truth_reads"] or audit["forward_calls"] != 18 or audit["I3_budget"]
                    or m["calls"] != 72 or m["fallbacks"] or m["max_tokens"] != STEP
                    or t["tokens"] != [STEP]*16 or t["total"] != 9216 or t["peak"] != STEP
                    or t["forwards"] != list(range(9))*2 or not t["verified_features_and_positions"]
                    or t["quotas"] != proto["quotas"][a] or t["implementation"] != impl
                    or t["layers"] != [[0,1,2,3]]*16 or t["dense_checks"] != 16*(j < proto["workers"])):
                raise ValueError(f"Invalid inference for {a}/{k}")
            with np.load(pred, allow_pickle=False) as f:
                measured = trace_summary(f["indices"], SCHEDULE[a])
            if any(t[name] != v for name,v in measured.items()):
                raise ValueError("Selection trace changed")
            checks += t["dense_checks"]
            diagnostics[a].append([sum(t["duplicate_cells"]), sum(t["repeated_indices"]),
                                   t["distinct_indices"]])
    return proto, {a: np.asarray(v) for a,v in diagnostics.items()}, checks


def controls(folder, proto):
    previous = folder / "i2"
    rope = folder / "i2_rope"
    r9 = read(previous / "metrics.json")
    pos = read(rope / "metrics.json")
    paths = [previous / "paired.npz", rope / "syn_paired.npz"]
    if (proto["baseline"] != r9["inference"] or r9["inference"] != sha(previous / "frozen.json")
            or proto["rope"] != pos["inference"] or pos["inference"] != sha(rope / "frozen.json")
            or r9["paired"] != sha(paths[0]) or pos["syn"]["paired"] != sha(paths[1])
            or pos["hist_order"] != ["dense", "1024", "indexed"]
            or proto["rows"] != read(previous / "protocol.json")["rows"]):
        raise ValueError("Changed R9 references")
    with np.load(paths[0], allow_pickle=False) as old, np.load(paths[1], allow_pickle=False) as idx:
        ids = [r["image"] for r in proto["rows"]]
        groups = [r["route"] for r in proto["rows"]]
        if (len(set(ids)) != 80 or len(set(groups)) != 80 or len(ids) != 80
                or any(f["ids"].tolist() != ids or f["groups"].tolist() != groups for f in (old,idx))
                or not np.array_equal(idx["hist"][:,:2], np.stack([old["dense"], old["1024"]], 1))):
            raise ValueError("R9 cohorts differ")
        return dict(**{a:old[a] for a in OLD[:-1]}, indexed=idx["hist"][:,2]), {
            a:old["counts_"+a] for a in ("flat","fresh")}, [r9["paired"],pos["syn"]["paired"]]


def ci(v):
    return [float(v[0]), *np.quantile(v[1:], [.025,.975]).tolist()]


def summarize(h, counts):
    n = 80
    w = np.vstack([np.ones(n), np.random.default_rng(1234).multinomial(n,np.full(n,1/n),10000)])
    class_mass = None
    vals = {}
    for a in (*OLD, *ARMS):
        v = h[a]
        y = v.reshape(n,13,13).sum(2)
        if (v.shape != (n,169) or v.dtype.kind not in "iu" or v.min() < 0 or y.sum(1).min() <= 0
                or (class_mass is not None and not np.array_equal(y, class_mass))):
            raise ValueError("Unpaired native class counts")
        class_mass = y
        vals[a] = iou(w @ v)
    for a in MECHANISMS:
        d = counts[a]
        if (d.shape != (80,3) or d.dtype.kind not in "iu" or d.max() > 9216 or d.min() < 0
                or not np.all(d[:,1]+d[:,2] == 9216)):
            raise ValueError("Wrong read counts")
    delta = {a+"-"+b:ci(vals[a]-vals[b]) for a,b in PAIRS}
    # Same RoPE intervention under equal allocation vs the complete fresh policy.
    interaction = vals["idx_fresh"]-vals["fresh"]-vals["idx_flat"]+vals["flat"]
    return dict(mIoU={a:float(v[0]) for a,v in vals.items()}, delta_pp=delta,
                phase_effect_fresh_minus_flat_pp=ci(interaction),
                mean_counts={a:dict(zip(COLS, counts[a].mean(0).tolist())) for a in MECHANISMS})


def score(out):
    from round9_i2_score import paired
    proto, diag, checks = verify(out)
    h, mapping, index_sha = paired(out, proto)
    old, old_diag, refs = controls(R9.parent, proto)
    if any(not np.array_equal(h[a],old[a]) for a in ("dense","1024")):
        raise ValueError("R8 and R9 reference confusion mismatch")
    h.update(old)
    diag.update(old_diag)
    scores = summarize(h, diag)
    rows = proto["rows"]
    file = out / "paired.npz"
    with file.open("xb") as f:
        np.savez_compressed(f, ids=[r["image"] for r in rows], groups=[r["route"] for r in rows],
                            **h, **{"counts_"+a:v for a,v in diag.items()})
    save(out / "metrics.json", dict(
        **scores, primary=proto["primary"], secondary=proto["secondary"], data="SynPASS13 historical",
        bootstrap=10000, seed=1234, unit="route", n=80, count_columns=COLS,
        interval="Paired [estimate, p2.5, p97.5] in percentage points. Pointwise, no multiplicity correction.",
        score="Pooled native confusion, 13 classes, IoU=0 at zero union. Recursion may change later picks.",
        code=sha(Path(__file__)), inference=sha(out/"frozen.json"), index=index_sha, mapping=mapping,
        paired=sha(file), controls=refs, dense_rotation_checks=checks,
        physical_forwards=18*len(rows)*len(ARMS), tokens=9216, peak=STEP))
    for k,v in scores.items():
        print(k,v,flush=True)


def replay(out, refs):
    """Offline check of the compact package only. No need for RGBs or a GPU."""
    proto = read(out/"protocol.json")
    report = read(out/"metrics.json")
    if (report["paired"] != sha(out/"paired.npz") or report["inference"] != sha(out/"frozen.json")
            or read(out/"frozen.json")["protocol"] != sha(out/"protocol.json")
            or proto["pilot"] or report["dense_rotation_checks"] != 16*len(ARMS)*proto["workers"]):
        raise ValueError("Invalid archive")
    old, old_counts, control_sha = controls(refs, proto)
    with np.load(out/"paired.npz", allow_pickle=False) as data:
        if (data["ids"].tolist() != [r["image"] for r in proto["rows"]]
                or data["groups"].tolist() != [r["route"] for r in proto["rows"]]
                or report["controls"] != control_sha
                or any(not np.array_equal(data[a], v) for a,v in old.items())
                or any(not np.array_equal(data["counts_"+a],v) for a,v in old_counts.items())):
            raise ValueError("Changed historical controls")
        result = summarize(data, {a:data["counts_"+a] for a in MECHANISMS})

    def compare(x,y):
        if isinstance(x,dict):
            return x.keys() == y.keys() and all(compare(x[k],y[k]) for k in x)
        return np.allclose(x,y,rtol=0,atol=1e-9)
    for k,v in result.items():
        if not compare(v,report[k]):
            raise ValueError("Mismatch in " + k)
    print("PASS R10 memory. Indexed minus previous fresh", result["delta_pp"]["idx_fresh-fresh"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ROOT/"results/round10/memory")
    p.add_argument("--references", type=Path, default=ROOT/"results/round9")
    args = p.parse_args()
    replay(args.folder, args.references)
