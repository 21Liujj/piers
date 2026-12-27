"""One pre-specified local composition model on the index10 semantic stream. CPU, NumPy only."""
import argparse
from round15_i1_context import heads, OUT as GLOBAL
from round13_i1_errors import CLASSES, evidence, ACTIONS
from round13_i1_spatial import PREVIOUS
from round15_i1_utility import (ROOT, OUT as REF, SPATIAL, PRIOR, Path, np, check, read,
    digest, write, same, SEED, DRAWS, ROUTES, CAPS, C, SPLITS, MODELS, RIDGE, features,
    predict, calibrate, evaluate, summary, diffs)

OUT = ROOT/"results/round16/i1_local"


def neighborhood(owner, src, dst, total, plain):
    # The caller sums all outcomes, including void, before exposing counts.
    check(total.ndim == 1 and (total > 0).all() and (src != dst).all()
          and len(owner) == len(total), "Contest rows")
    flat = (owner*C+src)*C+dst
    direct = np.bincount(flat, weights=total, minlength=100*C*C).astype(np.int64).reshape(100, C, C)
    outgoing, incoming = direct.sum(2), direct.sum(1)
    same(np.log1p(outgoing), plain[:, :, 2])
    same(np.log1p(incoming), plain[:, :, 3])
    adj = direct+direct.transpose(0, 2, 1)
    check(np.all(adj.diagonal(axis1=1, axis2=2) == 0)
          and adj.sum() == 2*total.sum(), "Undirected contacts")
    counts = adj[:, ~np.eye(C, dtype=bool)].reshape(100, C, C-1)
    h = np.log1p(counts)
    return h-h.mean(2, keepdims=True), counts


def fit_gates(area, fold, x, counts, ref, cuts, h):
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
    # No valid-pixel filter is applied to this histogram. Outcome column identities
    # disappear before constructing the per-class neighborhood.
    local, contacts = neighborhood(owner, src, dst, cells.sum(1, dtype=np.int64), plain)
    global_meta = read(GLOBAL/"metrics.json")
    check(global_meta["inputs"] == digest(REF/"metrics.json")
          and global_meta["code"] == digest(Path(__file__).with_name("round15_i1_context.py"))
          and global_meta["arms"] == ["centered", "context"], "R15 global anchor")
    anchor = np.unpackbits(np.frombuffer(bytes.fromhex(global_meta["gates_hex"]),
                                         dtype=np.uint8)).reshape(6, 2, 100, C).astype(bool)
    tp, truth, pixels = book[:, ACTIONS.index("unchanged")].astype(np.int64).transpose(1, 0, 2)
    positive = truth[:, :C] > 0
    counts = np.stack([tp, pixels-tp, truth-tp], 1)[:, :, :C]
    with np.load(REF/"paired.npz", allow_pickle=False) as z:
        gates, cuts = fit_gates(area, z["fold"], x, counts, z["index10_gates"][t, :, m],
                                z["index10_cuts"][t, :, m], local)
    same(gates[:, 0], anchor[:, 0])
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
                seed=SEED, draws=DRAWS, arms=["centered", "local"], columns=ledger["columns"],
                splits=np.asarray(SPLITS).tolist(), cuts=cuts.tolist(), gates_shape=list(gates.shape),
                gates_hex=np.packbits(gates).tobytes().hex())
    meta.update(global_control=digest(GLOBAL/"metrics.json"), total_candidates=int(contacts.sum()//2),
                by_class_contacts=contacts.sum((0, 2)).tolist(),
                no_contacts=(contacts.sum(2) == 0).sum(0).tolist(),
                eligible_no_contacts=((contacts.sum(2) == 0) & (area >= 16)).sum(0).tolist(),
                eligible=(area >= 16).sum(0).tolist())
    rows, alarms, class_recall = [], [], []
    for h, two in enumerate(gates):
        values = [assess(g, w if h == 0 else w[:1]) for g in two]
        rows.append([[int(al.sum())]+[float(v[k][0]) for k in ledger["columns"][1:]]
                     for v, al, _ in values])
        alarms.append([al for _, al, _ in values])
        class_recall.append([r.tolist() for _, _, r in values])
        same(rows[-1][0], ref["split_rows"][h][m])
        vg, ag, _ = assess(anchor[h, 1], w if h == 0 else w[:1])
        same([int(ag.sum())]+[float(vg[k][0]) for k in ledger["columns"][1:]],
             global_meta["rows"][h][1])
        if h == 0:
            meta["local_minus_global"] = diffs(values[1][0], vg)
            meta["primary"] = {}
            for name, g, (v, al, r) in zip(meta["arms"], two, values):
                block = summary(v, al, g, truth)
                if name == "centered":
                    same(block, ref["primary"][name])
                block.update(recall_by_class=r.tolist(), missed_by_class=(~g & positive).sum(0).tolist())
                meta["primary"][name] = block
            meta["delta"] = diffs(values[1][0], values[0][0])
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
        print("PASS local contacts, frozen R13 and R15 controls, six splits, calibration and paired intervals")
    else:
        write(OUT/"metrics.json", meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["score", "verify"])
    run(p.parse_args().stage == "verify")
