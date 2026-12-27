"""Matched-area cyclic sham occlusion. CPU scoring with R13, R17 and R18 controls."""
import argparse
from round13_i1_errors import CLASSES, evidence, ACTIONS
from round13_i1_spatial import PREVIOUS
from round15_i1_utility import (ROOT, OUT as REF, SPATIAL, PRIOR, Path, np, check, read,
    digest, write, same, SEED, DRAWS, ROUTES, CAPS, C, SPLITS, MODELS, RIDGE, features,
    predict, calibrate, evaluate, summary, diffs, ci)

from round18_i1_clip import OUT as CLIP, load_views, margin, WEIGHTS
from round17_i1_compete import OUT as COMPETE, competition

OUT = ROOT/"results/round21/i1_control"
ARMS = ["semantic", "centered", "control", "removal", "compete", "joint"]
PAIRS = [(2,1), (2,3), (2,0), (5,4), (5,2), (5,1), (5,3)]
OLD = ["confidence", "centered"]
SHIFTS = list(range(0,360,40))


def controls(ids, n, old):
    with np.load(OUT/"paired.npz", allow_pickle=False) as z, \
            np.load(CLIP/"paired.npz", allow_pickle=False) as anchor:
        check(z["ids"].tolist() == list(ids) and z["shifts"].tolist() == SHIFTS
              and np.array_equal(z["n"], n) and z["weights"].item() == WEIGHTS
              and z["source"].item() == digest(CLIP/"paired.npz")
              and z["code"].item() == digest(Path(__file__).with_name("round21_control_extract.py")),
              "R21 input cohort, shifts or extractor")
        sim, o = z["sim"], z["overlap"]
        err = np.max(np.abs(sim[:, :, 0]-anchor["sim"][:, :, 1]))
    check(sim.shape == (100, C, len(SHIFTS), C) and sim.dtype == np.float32
          and np.isfinite(sim).all() and np.abs(sim).max() <= 1.0001 and err < 2.e-5,
          "R18 replay or cosine tensor")
    check(o.shape == (100, C, len(SHIFTS)) and o.dtype == np.int64
          and np.array_equal(o[:, :, 0], n) and np.all(o <= n[:, :, None])
          and np.all(o >= np.maximum(0, 2*n-400**2)[:, :, None]), "Overlap bounds")
    for i, s in enumerate(SHIFTS):
        if 400-s in SHIFTS:
            check(np.array_equal(o[:, :, i], o[:, :, SHIFTS.index(400-s)]), "Inverse shifts")
    m = margin(sim, n)
    equal = o == n[:, :, None]
    check(np.max(np.abs(m-m[:, :, :1])[equal]) < 4.e-5, "Unchanged mask")
    z = m[:, :, 1:].mean(2)-m[:, :, 0]
    z[n == 0] = 0.
    frac = o[:, :, 1:]/n[:, :, None].clip(1)
    sham = old[:, :, 0]-m[:, :, 1:].mean(2)
    original = old[:, :, 0]-old[:, :, 1]
    check(np.abs(original-sham-z).max() < 4.e-5, "Margin decomposition")
    return z, original, sham, frac, float(err)


def mechanism(n, area, positive, original, sham, z, frac, w):
    eligible = area >= 16
    metrics = dict(removal=original, sham=sham, corrected=z, overlap=frac.mean(2))
    def estimate(group):
        den = w@group.sum(1)
        check(den.min() > 0, "Bootstrap denominator")
        return {k:(w@(x*group).sum(1))/den for k,x in metrics.items()}
    pos, neg = estimate(eligible & positive), estimate(eligible & ~positive)
    res = {"eligible_difference":{k:ci(pos[k]-neg[k]) for k in pos}}
    for key, group in (("nonempty", n > 0), ("positive_area16", eligible & positive),
                       ("negative_area16", eligible & ~positive)):
        f = frac[group]
        res[key] = dict(queries=int(group.sum()), counts_positive_z=int((z[group] > 0).sum()),
                        mean={k:ci(v) for k,v in estimate(group).items()},
                        overlap_quantiles=np.quantile(f.mean(1), [.25,.5,.75]).tolist(),
                        unchanged_shams=int((f == 1).sum()), disjoint_shams=int((f == 0).sum()),
                        fully_unchanged=int((f == 1).all(1).sum()),
                        mean_by_offset=f.mean(0).tolist())
    return res


def fit_arms(x, original, z, compete, fold, counts, area):
    def append(base, value):
        return np.concatenate([base, value[:, :, None]], axis=2)
    rival = append(x, compete)
    values = (x[:, :, :31], x, append(x, z), append(x, original), rival, append(rival, z))
    neg = counts[:, 0]+counts[:, 2] == 0
    gates = np.zeros((len(SPLITS), len(ARMS), 100, C), bool)
    cuts = np.zeros((len(SPLITS), len(ARMS), 5, 4))
    coef = np.zeros((len(SPLITS), len(ARMS)-2, 5, 2))
    for h, (a, b) in enumerate(SPLITS):
        for k in range(5):
            test = fold == k
            cal = (fold == (k+a)%5) | (fold == (k+b)%5)
            train = ~(test | cal)
            check((train.sum(), cal.sum(), test.sum()) == (40, 40, 20), "Fold overlap")
            for j, design in enumerate(values):
                _, raw, _, beta = predict(design, train, counts[train])
                score = raw.round(7)
                if j >= 2:
                    coef[h, j-2, k] = beta[-design.shape[-1]-2], beta[-1]
                cut = calibrate(score[cal], area[cal], neg[cal], 20, True)
                cuts[h, j, k] = cut
                gates[h, j, test] = (area[test] >= 16) & (score[test] > cut[0])
    return gates, cuts, coef


def changes(alarms, a, b, n, z, original, frac):
    before, after = alarms[0, b], alarms[0, a]
    first, revised = alarms[:, b].all(0), alarms[:, a].all(0)
    def detail(group):
        return {f"{i:03d}_{CLASSES[c]}":dict(n=int(n[i,c]), removal=float(original[i,c]),
                    corrected=float(z[i,c]), overlap=float(frac[i,c].mean()))
                for i,c in np.argwhere(group)}
    return dict(added=detail(after & ~before), withdrawn=detail(before & ~after),
                persistent_kept=detail(first & revised), persistent_lost=detail(first & ~revised),
                persistent_new=detail(revised & ~first))


def anchor(meta, parent, current, previous):
    def decode(record, field):
        shape = record["gates_shape"]
        data = np.frombuffer(bytes.fromhex(record[field]), np.uint8)
        return np.unpackbits(data)[:int(np.prod(shape))].reshape(shape)
    a, b = ARMS.index(current), parent["arms"].index(previous)
    for key in ("gates_hex", "alarms_hex"):
        same(decode(meta, key)[:, a], decode(parent, key)[:, b])
    for key in ("cuts", "class_recall_by_split", "class_alarms_by_split", "rows"):
        same(np.asarray(meta[key])[:, a], np.asarray(parent[key])[:, b])
    same(meta["primary"][current], parent["primary"][previous])


def run(stage):
    ledger = read(REF/"metrics.json")
    check(ledger["paired"] == digest(REF/"paired.npz") and ledger["models"] == MODELS
          and ledger["splits"] == np.asarray(SPLITS).tolist() and ledger["caps"] == list(CAPS)
          and ledger["spatial"] == digest(SPATIAL/"metrics.json")
          and read(SPATIAL/"metrics.json")["features"] == digest(SPATIAL/"features.npz")
          and RIDGE == 4, "R13 control")
    ref = ledger["profiles"]["index10"]["20"]
    ids, owner, src, dst, mass, cells, _, choices, book, _, _ = evidence()
    j = ROUTES.index("index10")
    with np.load(PREVIOUS/"counts.npz", allow_pickle=False) as z:
        areas = z["area"].astype(np.float64)
        area = areas.reshape(3, 100, C)[j]
    with np.load(PRIOR/"index10.npz", allow_pickle=False) as z:
        plain = z["features"]
    extra = features(ids, areas)[j]
    x = np.concatenate([plain, extra[:, :, :9], extra[:, :, 16:17]], 2)
    check(x.shape == (100, C, 32) and np.allclose(plain[:, :, 0], np.log1p(area)), "Area source")
    clip, past = read(CLIP/"metrics.json"), read(COMPETE/"metrics.json")
    for parent, archive, script in ((clip, CLIP, "round18_i1_clip.py"),
                                     (past, COMPETE, "round17_i1_compete.py")):
        check(parent["code"] == digest(Path(__file__).with_name(script))
              and parent["paired"] == digest(archive/"paired.npz")
              and parent["inputs"] == digest(REF/"metrics.json"), "Source arm")
    n, m = load_views(ids, area, False)
    z_corrected, original, sham, frac, err = controls(ids, n, m)
    z_rival, _ = competition(ids, area, extra)
    tp, truth, pixels = book[:, ACTIONS.index("unchanged")].astype(np.int64).transpose(1, 0, 2)
    positive = truth[:, :C] > 0
    counts = np.stack([tp, pixels-tp, truth-tp], 1)[:, :, :C]
    with np.load(REF/"paired.npz", allow_pickle=False) as z:
        gates, cuts, coef = fit_arms(x, original, z_corrected, z_rival, z["fold"], counts, area)
        for i, name in enumerate(OLD):
            same(gates[:, i], z["index10_gates"][CAPS.index(20), :, MODELS.index(name)])
            same(cuts[:, i], z["index10_cuts"][CAPS.index(20), :, MODELS.index(name)])
    w = np.vstack([np.ones(100), np.random.default_rng(SEED).multinomial(100, np.full(100, .01), DRAWS)])
    ix = np.arange(len(owner))
    total = cells.sum(1)
    def assess(gate, weights):
        active = choices["macro"] & gate[owner, src] & gate[owner, dst]
        def add(cls, qty):
            return np.bincount(owner*C+cls, weights=qty*active,
                               minlength=100*C).astype(np.int64).reshape(100, C)
        a, p = tp.copy(), pixels.copy()
        a[:, :C] += add(dst, cells[ix, dst])-add(src, cells[ix, src])
        p[:, :C] += add(dst, mass)-add(src, mass)
        after = area+add(dst, total)-add(src, total)
        v, alarm = evaluate(a, truth, p, gate, weights)
        check(np.array_equal(area >= 16, after >= 16) and (a >= 0).all() and (a <= p).all()
              and (p[:, :C] <= after).all() and (a <= truth).all()
              and not (alarm & ~(~positive & gate & (area >= 16))).any(), "Exchange")
        recall = 100*(a[:, :C]*gate/truth[:, :C].clip(1))
        return v, alarm, recall
    meta = dict(design=digest(OUT/"design.json"), code=digest(Path(__file__)),
                paired=digest(OUT/"paired.npz"), shifts=SHIFTS, replay_max_abs=err,
                clip=digest(CLIP/"metrics.json"), compete=digest(COMPETE/"metrics.json"),
                extractor=digest(Path(__file__).with_name("round21_control_extract.py")),
                inputs=digest(REF/"metrics.json"), actions=digest(PRIOR/"index10.npz"),
                classes=list(CLASSES[:C]), positive=positive.sum(0).tolist(),
                seed=SEED, draws=DRAWS, arms=ARMS, columns=ledger["columns"],
                splits=np.asarray(SPLITS).tolist(), cuts=cuts.tolist(), gates_shape=list(gates.shape),
                gates_hex=np.packbits(gates).tobytes().hex(), last_feature_coefficients=coef.tolist())
    meta["mechanism"] = mechanism(n, area, positive, original, sham, z_corrected, frac, w)
    rows, alarms, class_recall = [], [], []
    for h, split in enumerate(gates):
        vals = [assess(g, w if h == 0 else w[:1]) for g in split]
        rows.append([[int(al.sum())]+[float(v[k][0]) for k in ledger["columns"][1:]]
                     for v, al, _ in vals])
        alarms.append([al for _, al, _ in vals])
        class_recall.append([(r.sum(0)/positive.sum(0)).tolist() for _, _, r in vals])
        for i, old in enumerate(OLD):
            same(rows[-1][i], ref["split_rows"][h][MODELS.index(old)])
        if h == 0:
            meta["primary"] = {}
            for i, (v, al, _) in enumerate(vals):
                block = summary(v, al, split[i], truth)
                if i < 2:
                    same(block, ref["primary"][OLD[i]])
                block.update(recall_by_class=class_recall[0][i],
                             missed_by_class=(~split[i] & positive).sum(0).tolist())
                meta["primary"][ARMS[i]] = block
            meta["contrasts"] = {ARMS[a]+"-"+ARMS[b]:diffs(vals[a][0], vals[b][0]) for a,b in PAIRS}
            meta["class_recall_delta"] = {}
            for a,b in PAIRS:
                delta = (w@(vals[a][2]-vals[b][2]))/(w@positive).clip(1)
                key = ARMS[a]+"-"+ARMS[b]
                meta["class_recall_delta"][key] = {k:ci(delta[:, i]) for i,k in enumerate(CLASSES[:C])}
    meta["alarm_changes"] = {ARMS[a]+"-"+ARMS[b]:changes(np.asarray(alarms), a, b, n,
                             z_corrected, original, frac) for a,b in [(2,1), (2,3), (5,4), (5,1)]}
    meta["class_recall_by_split"] = class_recall
    meta["class_alarms_by_split"] = np.sum(alarms, axis=2).tolist()
    meta["rows"] = rows
    meta["mean"] = np.mean(rows, 0).tolist()
    meta["persistent_by_class"] = np.all(alarms, axis=0).sum(1).tolist()
    meta["alarms_hex"] = np.packbits(alarms).tobytes().hex()
    anchor(meta, clip, "removal", "removal")
    anchor(meta, past, "compete", "compete")
    if stage == "verify":
        same(meta, read(OUT/"metrics.json"))
        print("PASS R21 matched masks, R13, R17 and R18 controls, six splits and paired intervals")
    else:
        write(OUT/"metrics.json", meta)
    for off, block in zip(SPLITS, rows):
        print(off, [a[:5] for a in block[:3]])
    print(meta["contrasts"]["control-centered"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["selftest", "score", "verify"])
    run(p.parse_args().stage)
