"""One pre-specified context model on the index10 semantic stream. CPU, NumPy only."""
import argparse
from round10_presence import fit
from round13_i1_errors import CLASSES, evidence, ACTIONS
from round13_i1_spatial import PREVIOUS
from round15_i1_utility import (ROOT, OUT as REF, SPATIAL, PRIOR, Path, np, check, read,
    digest, write, same, SEED, DRAWS, ROUTES, CAPS, C, SPLITS, MODELS, RIDGE, features,
    predict, calibrate, evaluate, summary, diffs)

OUT = ROOT/"results/round15/i1_context"


def context(area):
    # Only the other ten classes. The denominator of a smoothed composition
    # cancels in the centered log ratio, so raw pixel counts suffice.
    other = np.stack([np.delete(np.log1p(area), i, axis=1) for i in range(C)], axis=1)
    return other-other.mean(2, keepdims=True)


def heads(x, h, train, counts):
    original, dual, _, coef = predict(x, train, counts)
    center = h[train].mean(0)
    scale = np.sqrt(((h[train]-center)**2).sum(2).mean(0)).clip(.001)
    block = (h-center)/scale[:, None]
    ext = (np.eye(C)[None, :, :, None]*block[:, :, None, :]).reshape(100, C, -1)
    check(np.allclose(ext[train].sum(2), 0) and np.allclose(ext[train].mean(0), 0)
          and np.allclose((ext[train]**2).sum(2).mean(0), 1), "Context normalization")
    plain = (x-coef[:32])/coef[32:64]
    z = np.concatenate([np.ones((100, C, 1)), plain, ext], 2)
    target = (counts[:, 0]+counts[:, 2] > 0).astype(float).ravel()
    beta = fit(z[train].reshape(-1, 143), target)
    # No change to the conditional recall head.
    return np.stack([dual, z@beta+(dual-original)]).round(7)


def fit_gates(area, fold, x, counts, ref, cuts):
    h = context(area)
    neg = counts[:, 0]+counts[:, 2] == 0
    gates = np.zeros((6, 2, 100, C), bool)
    records = np.zeros((6, 2, 5, 4))
    for j, (a, b) in enumerate(SPLITS):
        for k in range(5):
            test = fold == k
            cal = (fold == (k+a)%5) | (fold == (k+b)%5)
            train = ~(test | cal)
            check((train.sum(), cal.sum(), test.sum()) == (40, 40, 20), "Split")
            scores = heads(x, h, train, counts[train])
            for m, s in enumerate(scores):
                cut = calibrate(s[cal], area[cal], neg[cal], 20, True)
                records[j, m, k] = cut
                gates[j, m, test] = (area[test] >= 16) & (s[test] > cut[0])
    same(gates[:, 0], ref)
    same(records[:, 0], cuts)
    return gates, records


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
    tp, truth, pixels = book[:, ACTIONS.index("unchanged")].astype(np.int64).transpose(1, 0, 2)
    positive = truth[:, :C] > 0
    counts = np.stack([tp, pixels-tp, truth-tp], 1)[:, :, :C]
    with np.load(REF/"paired.npz", allow_pickle=False) as z:
        gates, cuts = fit_gates(area, z["fold"], x, counts, z["index10_gates"][t, :, m],
                                z["index10_cuts"][t, :, m])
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
                seed=SEED, draws=DRAWS, arms=["centered", "context"], columns=ledger["columns"],
                splits=np.asarray(SPLITS).tolist(), cuts=cuts.tolist(), gates_shape=list(gates.shape),
                gates_hex=np.packbits(gates).tobytes().hex())
    rows, alarms = [], []
    for h, two in enumerate(gates):
        values = [assess(g, w if h == 0 else w[:1]) for g in two]
        rows.append([[int(al.sum())]+[float(v[k][0]) for k in ledger["columns"][1:]]
                     for v, al, _ in values])
        alarms.append([al for _, al, _ in values])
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
    meta["rows"] = rows
    meta["mean"] = np.mean(rows, 0).tolist()
    meta["persistent_by_class"] = np.all(alarms, axis=0).sum(1).tolist()
    meta["alarms_hex"] = np.packbits(alarms).tobytes().hex()
    for off, pair in zip(SPLITS, rows):
        print(off, [a[:5] for a in pair])
    if verify:
        same(meta, read(OUT/"metrics.json"))
        print("PASS context, frozen baseline, six splits, calibration and paired intervals")
    else:
        write(OUT/"metrics.json", meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["score", "verify"])
    run(p.parse_args().stage == "verify")
