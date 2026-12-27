"""One CLIP occlusion variable, fixed controls and paired DensePASS replay on CPU."""
import argparse
from round13_i1_errors import CLASSES, evidence, ACTIONS
from round13_i1_spatial import PREVIOUS
from round15_i1_utility import (ROOT, OUT as REF, SPATIAL, PRIOR, Path, np, check, read,
    digest, write, same, SEED, DRAWS, ROUTES, CAPS, C, SPLITS, MODELS, RIDGE, features,
    predict, calibrate, evaluate, summary, diffs, ci)

OUT = ROOT/"results/round18/i1_clip"
ARMS = ["semantic", "centered", "removal", "semantic_removal", "full", "only"]
PAIRS = [(2, 1), (2, 0), (2, 4), (2, 5), (3, 0), (2, 3)]
OLD = ["confidence", "centered"]
PROMPTS = ("a photo of a {}.", "a street scene with {}.", "a close-up photo of {}.")
WEIGHTS = "9ecdaef325b20e7283dc6a32f92aa638d100899e4f084c2462d3832eeea0b26e"


def margin(sim, n):
    # Exclude the query's own prompt from each view's competing maximum.
    own = np.arange(C)
    score = sim.astype(np.float64)
    positive = score[:, own, :, own].transpose(1, 0, 2).copy()
    score[:, own, :, own] = -np.inf
    m = positive-score.max(3)
    m[n == 0] = 0.
    return m


def load_views(ids, area, synthetic):
    if synthetic:
        rng = np.random.default_rng(1842)
        sim = rng.uniform(-.5, .5, (100, C, 3, C)).astype(np.float32)
        n = np.ceil(area*400/2048).astype(np.int64)
    else:
        with np.load(OUT/"paired.npz", allow_pickle=False) as z, \
                np.load(SPATIAL/"features.npz", allow_pickle=False) as old, \
                np.load(PREVIOUS/"counts.npz", allow_pickle=False) as raw:
            check(z["ids"].tolist() == list(ids) and np.array_equal(z["rgb"], raw["rgb"])
                  and np.array_equal(z["area"], area)
                  and z["streams"].item() == old["streams"].item()
                  and z["code"].item() == digest(Path(__file__).with_name("round18_clip_extract.py"))
                  and z["weights"].item() == WEIGHTS
                  and z["prompts"].tolist() == [p.format(c) for c in CLASSES[:C] for p in PROMPTS],
                  "Image, extractor, weights or prompt mismatch")
            sim, n = z["sim"], z["n"]
            start = z["start"]
            check(start.shape == area.shape and ((start >= 0) & (start < 2048)).all()
                  and (start[n == 0] == 0).all()
                  and np.allclose(sim[:, :, 0][n == 0], sim[:, :, 1][n == 0], atol=1e-5, rtol=0),
                  "Crop start or empty mask consistency")
    check(sim.shape == (100, C, 3, C) and sim.dtype == np.float32 and np.isfinite(sim).all()
          and np.abs(sim).max() <= 1.0001, "View cosine tensor")
    check(n.shape == (100, C) and n.dtype == np.int64 and (n >= 0).all()
          and (n <= np.minimum(area, 400**2)).all() and (n*2048 >= area*400).all(),
          "Support must match a densest 400-column cyclic crop")
    m = margin(sim, n)
    if synthetic:
        for c in range(C):
            x = sim[:, c].astype(float)
            check(np.array_equal(m[:, c], np.where(n[:, c, None] > 0,
                  x[:, :, c]-np.delete(x, c, axis=2).max(2), 0.)), "Independent margin check")
        toy = np.zeros((2, C, 3, C))
        toy[:, 0, 0, :3] = [.75, .25, .5]
        toy[:, 0, 1, :3] = [.25, .75, .5]
        toy[:, 0, 2, :3] = [.5, .5, .25]
        support = np.zeros((2, C), int)
        support[0, 0] = 1
        vals = margin(toy, support)
        same(vals[0, 0], [.25, -.5, 0.])
        check(not vals[1].any(), "Masked empty crop")
    return n, m


def fit_arms(x, margin3, fold, counts, area):
    full, erased, only = margin3.transpose(2, 0, 1)
    sem = x[:, :, :31]
    def append(base, value):
        return np.concatenate([base, value[:, :, None]], axis=2)
    values = (sem, x, append(x, full-erased), append(sem, full-erased),
              append(x, full), append(x, only))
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


def coverage(n, area, m, selection):
    use = selection & (n > 0)
    delta = m[:, :, 0]-m[:, :, 1]
    return dict(queries=int(selection.sum()), nonempty=int(use.sum()),
                full_area=int(area[use].sum()), crop_area=int(n[use].sum()),
                positive_delta=int((delta[use] > 0).sum()),
                mean_delta=float(delta[use].mean()) if use.any() else "undefined",
                median_coverage=float(np.median(n[use]/area[use])) if use.any() else "undefined")


def changes(alarms, n, area, m):
    before, after = alarms[0, 1:3]
    original, revised = alarms[:, 1:3].all(0)
    check(before.sum() == 25 and original.sum() == 13, "R13 alarm identity")
    def details(which):
        return {f"{i:03d}_{CLASSES[c]}": dict(n=int(n[i, c]), area=int(area[i, c]),
                margins=m[i, c].tolist(), removal=float(m[i, c, 0]-m[i, c, 1]))
                for i, c in np.argwhere(which)}
    return dict(added=details(after & ~before), withdrawn=details(before & ~after),
                persistent_kept=details(original & revised), persistent_lost=details(original & ~revised),
                persistent_new=details(revised & ~original))


def run(stage):
    synthetic = stage == "selftest"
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
    n, m = load_views(ids, area, synthetic)
    tp, truth, pixels = book[:, ACTIONS.index("unchanged")].astype(np.int64).transpose(1, 0, 2)
    positive = truth[:, :C] > 0
    counts = np.stack([tp, pixels-tp, truth-tp], 1)[:, :, :C]
    with np.load(REF/"paired.npz", allow_pickle=False) as z:
        gates, cuts, coef = fit_arms(x, m, z["fold"], counts, area)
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
                paired="synthetic" if synthetic else digest(OUT/"paired.npz"),
                inputs=digest(REF/"metrics.json"), actions=digest(PRIOR/"index10.npz"),
                classes=list(CLASSES[:C]), positive=positive.sum(0).tolist(),
                seed=SEED, draws=DRAWS, arms=ARMS, columns=ledger["columns"],
                splits=np.asarray(SPLITS).tolist(), cuts=cuts.tolist(), gates_shape=list(gates.shape),
                gates_hex=np.packbits(gates).tobytes().hex(), clip_coefficients=coef.tolist())
    meta["support"] = {k:coverage(n, area, m, g) for k, g in
                       (("all", np.ones_like(positive)), ("positive", positive),
                        ("negative", ~positive), ("positive_area16", positive & (area >= 16)),
                        ("negative_area16", ~positive & (area >= 16)))}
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
            class_delta = (w@(vals[2][2]-vals[1][2]))/(w@positive).clip(1)
            meta["class_recall_delta"] = {k:ci(class_delta[:, i]) for i,k in enumerate(CLASSES[:C])}
    meta["alarm_changes"] = changes(np.asarray(alarms), n, area, m)
    meta["class_recall_by_split"] = class_recall
    meta["class_alarms_by_split"] = np.sum(alarms, axis=2).tolist()
    meta["rows"] = rows
    meta["mean"] = np.mean(rows, 0).tolist()
    meta["persistent_by_class"] = np.all(alarms, axis=0).sum(1).tolist()
    meta["alarms_hex"] = np.packbits(alarms).tobytes().hex()
    if synthetic:
        print("PASS synthetic CLIP views only, toy margins, six arms, six splits, frozen controls; no files written")
        return
    if stage == "verify":
        same(meta, read(OUT/"metrics.json"))
        print("PASS CLIP evidence, R13 controls, six arms, six splits, paired intervals and alarm identities")
    else:
        write(OUT/"metrics.json", meta)
    for off, block in zip(SPLITS, rows):
        print(off, [a[:5] for a in block[:3]])
    print(meta["contrasts"]["removal-centered"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["selftest", "score", "verify"])
    run(p.parse_args().stage)
