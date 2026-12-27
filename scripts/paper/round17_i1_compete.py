"""One pre-specified competing text support feature on the index10 semantic stream. CPU, NumPy only."""
import argparse
from round13_i1_errors import CLASSES, evidence, ACTIONS
from round13_i1_spatial import PREVIOUS
from round16_i1_yaw import fit_gates
from round15_i1_utility import (ROOT, OUT as REF, SPATIAL, PRIOR, Path, np, check, read,
    digest, write, same, SEED, DRAWS, ROUTES, CAPS, C, SPLITS, MODELS, RIDGE, features,
    evaluate, summary, diffs)

OUT = ROOT/"results/round17/i1_compete"


def competition(ids, area, extra):
    with np.load(OUT/"paired.npz", allow_pickle=False) as z, \
            np.load(SPATIAL/"features.npz", allow_pickle=False) as old:
        events, text = z["events"], z["text_area"]
        check(z["ids"].tolist() == old["ids"].tolist() == list(ids)
              and z["code"].item() == digest(Path(__file__).with_name("round17_compete_extract.py"))
              and np.array_equal(z["hashes"], old["hashes"])
              and z["streams"].item() == old["streams"].item()
              and np.array_equal(area, z["area"]), "Unmatched semantic/text streams")
    check(events.shape == (100, C, 13, 4) and events.dtype == np.int64 and events.min() >= 0
          and text.shape == (100, C) and text.dtype == np.int64
          and np.all((text >= 0) & (text <= 400*2048))
          and np.array_equal(events.sum((2, 3)), area)
          and not events[:, :, C:, 1::2].any()
          and not events.diagonal(axis1=1, axis2=2).any(), "Event partition")
    # Marginalize the runner-up to recover |S_c intersect T_c| for all 13 alternatives,
    # but exclude the last two runner-up classes from both N and B below.
    aligned = events[:, :, :, 2:].sum((2, 3))
    for i, ref in ((9, text), (18, text), (11, aligned)):
        check(np.array_equal(np.rint(np.expm1(extra[:, :, i])), ref), "R13 text or overlap")
    yaw = ROOT/"results/round16/i1_yaw"
    with np.load(yaw/"paired.npz", allow_pickle=False) as z:
        check(read(yaw/"metrics.json")["paired"] == digest(yaw/"paired.npz")
              and z["ids"].tolist() == list(ids) and np.array_equal(z["text_area"], text)
              and np.array_equal(z["overlap"][:, :, 0], aligned), "R16 alignment")
    known = events[:, :, :C, :]
    n = known[:, :, :, 2:].sum((2, 3))
    both = known[:, :, :, 3].sum(2)
    runner_text = (known[:, :, :, 1]+known[:, :, :, 3]).sum(1)
    check(np.all(both <= n) and np.all(n <= aligned) and np.all(aligned <= text)
          and np.all(aligned+runner_text <= text), "Competing mask mass")
    ratio = both/(1.+n)
    return ratio, dict(observed=known.sum((2, 3)), overlap=aligned, N=n, B=both, ratio=ratio)


def distribution(info, group):
    check(group.dtype == bool and group.any(), "Empty denominator")
    val = {k: x[group] for k, x in info.items()}
    n, b, z = val["N"], val["B"], val["ratio"]
    return dict(queries=int(group.sum()), observed=int((val["observed"] > 0).sum()),
                aligned=int((val["overlap"] > 0).sum()), supported=int((n > 0).sum()),
                both=int((b > 0).sum()), zero=int((z == 0).sum()), mean=float(z.mean()),
                supported_mean=float(z[n > 0].mean()) if (n > 0).any() else "undefined",
                pixels={k: int(v.sum()) for k, v in val.items() if k != "ratio"})


def changes(alarms, info):
    first, new = alarms[0]
    stable, revised = np.all(alarms, axis=0)
    check(first.sum() == 25 and stable.sum() == 13, "Original 32-feature gate")
    def profile(use):
        return {f"{i:03d}_{CLASSES[c]}":dict(N=int(info["N"][i, c]),
                    B=int(info["B"][i, c]), overlap=int(info["overlap"][i, c]))
                for i, c in np.argwhere(use)}
    return dict(added=profile(new & ~first), withdrawn=profile(first & ~new),
                persistent_kept=profile(stable & revised), persistent_lost=profile(stable & ~revised),
                persistent_new=profile(revised & ~stable), baseline=distribution(info, first),
                augmented=distribution(info, new), original_persistent=distribution(info, stable))


def run(verify):
    ledger = read(REF/"metrics.json")
    check(ledger["paired"] == digest(REF/"paired.npz") and ledger["models"] == MODELS
          and ledger["splits"] == np.asarray(SPLITS).tolist() and ledger["caps"] == list(CAPS)
          and ledger["spatial"] == digest(SPATIAL/"metrics.json")
          and read(SPATIAL/"metrics.json")["features"] == digest(SPATIAL/"features.npz")
          and RIDGE == 4, "Changed prior")
    ref = ledger["profiles"]["index10"]["20"]
    ids, owner, src, dst, mass, cells, _, choices, book, _, _ = evidence()
    j, m, t = ROUTES.index("index10"), MODELS.index("centered"), CAPS.index(20)
    with np.load(PREVIOUS/"counts.npz", allow_pickle=False) as z:
        areas = z["area"].astype(np.float64)
        area = areas.reshape(3, 100, C)[j]
    with np.load(PRIOR/"index10.npz", allow_pickle=False) as z:
        plain = z["features"]
    extra = features(ids, areas)[j]
    x = np.concatenate([plain, extra[:, :, :9], extra[:, :, 16:17]], 2)
    check(x.shape == (100, C, 32) and np.allclose(plain[:, :, 0], np.log1p(area))
          and np.all(area.sum(1) <= 400*2048), "Area source")
    z_compete, info = competition(ids, area, extra)
    tp, truth, pixels = book[:, ACTIONS.index("unchanged")].astype(np.int64).transpose(1, 0, 2)
    positive = truth[:, :C] > 0
    counts = np.stack([tp, pixels-tp, truth-tp], 1)[:, :, :C]
    with np.load(REF/"paired.npz", allow_pickle=False) as z:
        gates, cuts, coeff = fit_gates(area, z["fold"], x, counts, z["index10_gates"][t, :, m],
                                z["index10_cuts"][t, :, m], z_compete)
    w = np.vstack([np.ones(100), np.random.default_rng(SEED).multinomial(100, np.full(100, .01), DRAWS)])
    ix = np.arange(len(owner))
    def assess(gate, weights):
        active = choices["macro"] & gate[owner, src] & gate[owner, dst]
        def add(cls, qty):
            return np.bincount(owner*C+cls, weights=qty*active,
                               minlength=100*C).astype(np.int64).reshape(100, C)
        a, p = tp.copy(), pixels.copy()
        a[:, :C] += add(dst, cells[ix, dst])-add(src, cells[ix, src])
        p[:, :C] += add(dst, mass)-add(src, mass)
        total = cells.sum(1)
        after = area+add(dst, total)-add(src, total)
        v, alarm = evaluate(a, truth, p, gate, weights)
        check(np.array_equal(area >= 16, after >= 16) and (a >= 0).all() and (a <= p).all()
              and (p[:, :C] <= after).all() and (a <= truth).all()
              and not (alarm & ~(~positive & gate & (area >= 16))).any(), "Exchange")
        recall = 100*(a[:, :C]*gate/truth[:, :C].clip(1)).sum(0)/positive.sum(0)
        return v, alarm, recall
    meta = dict(design=digest(OUT/"design.json"), code=digest(Path(__file__)),
                inputs=digest(REF/"metrics.json"), actions=digest(PRIOR/"index10.npz"),
                classes=list(CLASSES[:C]), positive=positive.sum(0).tolist(),
                seed=SEED, draws=DRAWS, arms=["centered", "compete"], columns=ledger["columns"],
                splits=np.asarray(SPLITS).tolist(), cuts=cuts.tolist(), gates_shape=list(gates.shape),
                gates_hex=np.packbits(gates).tobytes().hex())
    meta.update(extractor=digest(Path(__file__).with_name("round17_compete_extract.py")),
                paired=digest(OUT/"paired.npz"), compete_coefficients=coeff.tolist(),
                fit_source=digest(Path(__file__).with_name("round16_i1_yaw.py")),
                distribution={name: distribution(info, g) for name, g in
                              (("all", np.ones_like(positive)), ("positive", positive),
                               ("negative", ~positive), ("positive_area16", positive & (area >= 16)),
                               ("negative_area16", ~positive & (area >= 16)))})
    rows, alarms, class_recall = [], [], []
    for h, two in enumerate(gates):
        values = [assess(g, w if h == 0 else w[:1]) for g in two]
        rows.append([[int(al.sum())]+[float(v[k][0]) for k in ledger["columns"][1:]]
                     for v, al, _ in values])
        alarms.append([al for _, al, _ in values])
        class_recall.append([r.tolist() for _, _, r in values])
        same(rows[-1][0], ref["split_rows"][h][m])
        if h == 0:
            meta["primary"] = {}
            for name, g, (v, al, r) in zip(meta["arms"], two, values):
                block = summary(v, al, g, truth)
                if name == "centered":
                    same(block, ref["primary"][name])
                block.update(recall_by_class=r.tolist(), missed_by_class=(~g & positive).sum(0).tolist())
                meta["primary"][name] = block
            meta["delta"] = diffs(values[1][0], values[0][0])
    meta["alarm_changes"] = changes(np.asarray(alarms), info)
    meta["support_by_class"] = {name: distribution(info, np.broadcast_to(
        np.arange(C) == k, positive.shape)) for k, name in enumerate(CLASSES[:C])}
    meta["class_recall_by_split"] = class_recall
    meta["class_alarms_by_split"] = np.sum(alarms, axis=2).tolist()
    meta["rows"] = rows
    meta["mean"] = np.mean(rows, 0).tolist()
    meta["persistent_by_class"] = np.all(alarms, axis=0).sum(1).tolist()
    meta["alarms_hex"] = np.packbits(alarms).tobytes().hex()
    for off, pair in zip(SPLITS, rows):
        print(off, [a[:5] for a in pair])
    if verify:
        same(meta, read(OUT/"metrics.json"))
        print("PASS competition partition, R13 alignment and baseline, six splits, calibration and paired intervals")
    else:
        write(OUT/"metrics.json", meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["score", "verify"])
    run(p.parse_args().stage == "verify")
