"""Validate the unchanged competition feature on three frozen semantic streams. CPU, NumPy only."""
import argparse
from round13_i1_errors import CLASSES, STRIDE, load
from round17_i1_compete import distribution, OUT as MAIN, competition as index_competition
from round16_i1_yaw import fit_gates
from round15_i1_utility import (ROOT, OUT as REF, SPATIAL, PRIOR, Path, np, check, read,
    digest, write, same, SEED, DRAWS, ROUTES, CAPS, C, SPLITS, MODELS, RIDGE, features,
    evaluate, summary, diffs)

OUT = ROOT/"results/round17/i1_transfer"


def evidence(source, old):
    ids, _, _, _, _, areas, *_ = source
    with np.load(OUT/"paired.npz", allow_pickle=False) as z, \
            np.load(SPATIAL/"features.npz", allow_pickle=False) as r, \
            np.load(MAIN/"paired.npz", allow_pickle=False) as b:
        events, text, area = z["events"], z["text_area"], z["area"]
        check(events.shape == (3, 100, C, 13, 4)
              and z["ids"].tolist() == r["ids"].tolist() == b["ids"].tolist() == list(ids)
              and z["code"].item() == digest(Path(__file__).with_name("round17_transfer_extract.py"))
              and z["routes"].tolist() == list(ROUTES)
              and np.array_equal(z["hashes"], r["hashes"]) and np.array_equal(z["hashes"], b["hashes"])
              and z["streams"].item() == r["streams"].item() == b["streams"].item()
              and np.array_equal(area, r["area"]) and np.array_equal(area.reshape(300, C), areas)
              and np.array_equal(text, b["text_area"]) and np.array_equal(events[2], b["events"])
              and old["paired"] == digest(MAIN/"paired.npz")
              and old["code"] == digest(Path(__file__).with_name("round17_i1_compete.py"))
              and old["extractor"] == digest(Path(__file__).with_name("round17_compete_extract.py"))
              and old["fit_source"] == digest(Path(__file__).with_name("round16_i1_yaw.py")),
              "Unmatched streams or primary protocol")
    return events, text


def competition(events, text, area, extra):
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
    known = events[:, :, :C, :]
    n = known[:, :, :, 2:].sum((2, 3))
    both = known[:, :, :, 3].sum(2)
    runner_text = (known[:, :, :, 1]+known[:, :, :, 3]).sum(1)
    check(np.all(both <= n) and np.all(n <= aligned) and np.all(aligned <= text)
          and np.all(aligned+runner_text <= text), "Competing mask mass")
    ratio = both/(1.+n)
    return ratio, dict(observed=known.sum((2, 3)), overlap=aligned, N=n, B=both, ratio=ratio)


def changes(alarms, info):
    first, new = alarms[0]
    stable, revised = np.all(alarms, axis=0)
    def profile(use):
        return {f"{i:03d}_{CLASSES[c]}":dict(N=int(info["N"][i, c]),
                    B=int(info["B"][i, c]), overlap=int(info["overlap"][i, c]))
                for i, c in np.argwhere(use)}
    return dict(added=profile(new & ~first), withdrawn=profile(first & ~new),
                persistent_kept=profile(stable & revised), persistent_lost=profile(stable & ~revised),
                persistent_new=profile(revised & ~stable), baseline=distribution(info, first),
                augmented=distribution(info, new), original_persistent=distribution(info, stable))


def route(source, j, events, text, extra, ledger, w):
    ids, fold, _, _, native, areas, offsets, delta, hist = source
    name = ROUTES[j]
    m, t = MODELS.index("centered"), CAPS.index(20)
    ref = ledger["profiles"][name]["20"]
    path = PRIOR/(name+".npz")
    check(read(PRIOR/"metrics.json")["profiles"][name]["arrays"] == digest(path),
          "Changed R13 action")
    start = 100*j
    area = areas[start:start+100].astype(np.float64)
    edges = offsets[start:start+101]
    owner = np.repeat(np.arange(100), np.diff(edges))
    keys = np.concatenate([np.cumsum(delta[a:b])-1 for a, b in zip(edges, edges[1:])])
    sig, pixel = np.divmod(keys, STRIDE)
    pair = sig//800
    src, dst = np.divmod(pair, C)
    column = ((sig//32 % 25)*16+pixel//4)*4+(sig//8 % 4)
    with np.load(path, allow_pickle=False) as z:
        plain = z["features"]
        tables = np.unpackbits(np.stack([z["macro_"+str(i)] for i in range(5)]), axis=2)
        macro = tables[fold[owner], pair, column].astype(bool)
    cells = hist[edges[0]:edges[-1]]
    mass = cells[:, :13].sum(1, dtype=np.int64)
    x = np.concatenate([plain, extra[:, :, :9], extra[:, :, 16:17]], 2)
    check(x.shape == (100, C, 32) and np.allclose(plain[:, :, 0], np.log1p(area))
          and np.all(area.sum(1) <= 400*2048), "Area source")
    z_compete, info = competition(events, text, area, extra)
    if name == "index10":
        baseline_feature, details = index_competition(ids, area, extra)
        same(z_compete, baseline_feature)
        same(info, details)
    raw = native[start:start+100].astype(np.int64)
    tp, truth, pixels = raw.diagonal(axis1=1, axis2=2), raw.sum(2), raw.sum(1)
    positive = truth[:, :C] > 0
    counts = np.stack([tp, pixels-tp, truth-tp], 1)[:, :, :C]
    with np.load(REF/"paired.npz", allow_pickle=False) as z:
        same(z["fold"], fold)
        gates, cuts, coeff = fit_gates(area, fold, x, counts, z[name+"_gates"][t, :, m],
                                      z[name+"_cuts"][t, :, m], z_compete)
    ix = np.arange(len(owner))
    def assess(gate, weights):
        active = macro & gate[owner, src] & gate[owner, dst]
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
    meta = dict(actions=digest(path),
                classes=list(CLASSES[:C]), positive=positive.sum(0).tolist(),
                seed=SEED, draws=DRAWS, arms=["centered", "compete"], columns=ledger["columns"],
                splits=np.asarray(SPLITS).tolist(), cuts=cuts.tolist(), gates_shape=list(gates.shape),
                gates_hex=np.packbits(gates).tobytes().hex())
    meta.update(compete_coefficients=coeff.tolist(),
                distribution={key: distribution(info, g) for key, g in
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
    return meta


def run(verify):
    ledger = read(REF/"metrics.json")
    check(ledger["paired"] == digest(REF/"paired.npz") and ledger["models"] == MODELS
          and ledger["splits"] == np.asarray(SPLITS).tolist() and ledger["caps"] == list(CAPS)
          and ledger["spatial"] == digest(SPATIAL/"metrics.json")
          and read(SPATIAL/"metrics.json")["features"] == digest(SPATIAL/"features.npz")
          and RIDGE == 4, "Changed prior")
    old = read(MAIN/"metrics.json")
    check(old["inputs"] == digest(REF/"metrics.json") and old["design"] == digest(MAIN/"design.json"),
          "Changed primary reference")
    source = load()
    events, text = evidence(source, old)
    extra = features(source[0], source[5])
    w = np.vstack([np.ones(100), np.random.default_rng(SEED).multinomial(100, np.full(100, .01), DRAWS)])
    report = dict(code=digest(Path(__file__)), design=digest(OUT/"design.json"),
                  paired=digest(OUT/"paired.npz"), routes=list(ROUTES), profiles={},
                  extractor=digest(Path(__file__).with_name("round17_transfer_extract.py")),
                  reference=digest(MAIN/"metrics.json"))
    for j, name in enumerate(ROUTES):
        stats = route(source, j, events[j], text, extra[j], ledger, w)
        report["profiles"][name] = stats
        if name == "index10":
            same(stats, {key: old[key] for key in stats})
        change = np.diff(np.array(stats["rows"]), axis=1)[:, 0]
        both = int(((change[:, 0] < 0) & (change[:, 2] >= 0)).sum())
        print(name, "FPR", stats["delta"]["negative_fpr"], "recall",
              stats["delta"]["positive_recall"], "joint wins", both, flush=True)
    if verify:
        same(report, read(OUT/"metrics.json"))
        print("PASS three routes, index10 identity, original gates, six splits and paired intervals")
    else:
        write(OUT/"metrics.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["score", "verify"])
    run(p.parse_args().stage == "verify")
