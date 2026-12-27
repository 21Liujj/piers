"""Read-only replay with verify. score writes new R15 utility summaries once."""
import argparse
from round13_i1_spatial import (ROOT, Path, np, load, read, digest, same, check, write, ci,
    SEED, DRAWS, ROUTES, CAPS, C, PRIOR, GATES, predict, calibrate, dimensions, evaluate,
    OUT as SPATIAL, NAMES, features, SPLITS, TEXT, STATS)
from round10_presence import sigmoid, RIDGE


OUT = ROOT/"results/round15/i1_utility"
MODELS = ["dual40", "utility22", "confidence", "utility31", "centered", "utility",
          "presence", "area40"]
FIELDS = ["negative_fpr", "positive_recall", "mask11", "miou13", "fp", "tp", "positive_iou"]
PAIRS = [("utility", "centered"), ("utility", "presence"), ("utility", "utility31"),
         ("utility", "area40"), ("utility31", "confidence"), ("utility22", "dual40")]


def weighted_logit(x, y, w):
    """Sum weighted Bernoulli losses plus the unchanged R13 quadratic penalty."""
    check(np.all((w >= 0) & (w <= 1)) and w[y].sum() > 0 and (w[~y] == 1).all()
          and (~y).any(), "Empty training class or invalid gain")
    reg = np.diag([0.] + [RIDGE] * (x.shape[1] - 1))
    beta = np.zeros(x.shape[1])
    def loss(b):
        z = x @ b
        return (w * (np.logaddexp(0., z) - y * z)).sum() + .5 * b @ reg @ b
    for _ in range(50):
        p = sigmoid(x @ beta)
        g = x.T @ (w * (p - y)) + reg @ beta
        if abs(g).max() < 1e-6:
            return beta
        h = x.T @ ((w*p*(1-p))[:, None] * x) + reg
        step = np.linalg.solve(h, g)
        for _ in range(30):
            if loss(beta-step) <= loss(beta) - .0001 * g @ step:
                break
            step *= .5
        else:
            raise RuntimeError("No descent in weighted objective")
        beta -= step
    raise RuntimeError("Weighted logistic fit did not converge")


def rank(x, fit, counts):
    # counts contains fitting rows only, independent of calibration and test labels.
    z = x[fit].reshape(-1, x.shape[-1])
    center, scale = z.mean(0), z.std(0).clip(.001)
    design = np.concatenate([np.ones((*x.shape[:2], 1)), (x-center)/scale], axis=2)
    train = design[fit].reshape(len(z), -1)
    tp, _, fn = counts.transpose(1, 0, 2).reshape(3, -1)
    positive = tp + fn > 0
    weights = np.where(positive, tp/(tp+fn).clip(1), 1.)
    beta = weighted_logit(train, positive, weights)
    presence, dual, _, old = predict(x, fit, counts)
    # Both heads must see exactly the old feature statistics.
    same(old[:2*x.shape[-1]], np.r_[center, scale])
    return dual, design @ beta, presence, beta


def train_gates(fold, plain, extra, area, counts):
    check(TEXT[7] == "conditional_correlation" and plain.shape == (100, C, 22), "R13 features")
    conf = np.concatenate([plain, extra[:, :, :9]], axis=2)
    centered = np.concatenate([conf, extra[:, :, 16:17]], axis=2)
    negative = counts[:, 0] + counts[:, 2] == 0
    check(negative.sum() == 231 and centered.shape == (100, 11, 32), "Sample layout")
    h, m = len(SPLITS), len(MODELS)
    gates = np.zeros((len(CAPS), h, m, 100, C), bool)
    cuts = np.zeros((len(CAPS), h, m, 5, 4))
    coef = np.zeros((h, 5, 33))
    scores = np.zeros((h, 100, C))
    for k in range(5):
        test = fold == k
        for j, (a, b) in enumerate(SPLITS):
            tune = (fold == (k+a)%5) | (fold == (k+b)%5)
            fit = ~(tune | test)
            check((fit.sum(), tune.sum(), test.sum()) == (40, 40, 20)
                  and not (test & tune).any(), "Leaking split")
            rows = []
            for design in (plain, conf, centered):
                dual, direct, presence, beta = rank(design, fit, counts[fit])
                rows.extend([dual, direct])
            rows.extend([presence, area])
            coef[j, k] = beta
            scores[j, test] = direct[test].round(7)
            for n, value in enumerate(rows):
                score = value.round(7)
                for i, cap in enumerate(CAPS):
                    cut = calibrate(score[tune], area[tune], negative[tune], cap, True)
                    cuts[i, j, n, k] = cut
                    gates[i, j, n, test] = (area[test] >= 16) & (score[test] > cut[0])
    return dict(gates=gates, cuts=cuts, centered_beta=coef, centered_scores=scores)


def control(data, old, route, ref):
    path = SPATIAL/(route+".npz")
    check(digest(path) == ref["arrays"], "R13 spatial archive changed")
    with np.load(path, allow_pickle=False) as z:
        for key in ("dual40", "confidence", "centered"):
            a, b = MODELS.index(key), NAMES.index(key)
            check(np.array_equal(data["gates"][:, :, a], z["gates"][:, :, b]), "Gate "+key)
            same(data["cuts"][:, :, a], z["calibration"][:, :, b])
        for k in range(5):
            # Stored dual parameters already contain these normalization constants.
            data["standardize_"+str(k)] = z["centered_"+str(k)][:64]
    check(np.array_equal(data["gates"][:, 0, MODELS.index("area40")],
                         old["gates"][:, GATES.index("area40")]), "Area40 anchor")


def summary(v, alarms, gate, truth):
    small = (truth[:, :C] > 0) & (truth[:, :C] < 1024)
    return dict(metrics={k: ci(v[k]) for k in FIELDS}, alarms=int(alarms.sum()),
                alarms_by_class=alarms.sum(0).tolist(), accepted=int(gate.sum()),
                small_passed=int((gate & small).sum()), small_total=int(small.sum()))


def diffs(a, b):
    return {k: ci(a[k]-b[k]) for k in FIELDS}


def route(source, j, spatial, w, ref, votes, original):
    name = ROUTES[j]
    base, area, owner, d, c, raw, valid, won, lost, pred, old = dimensions(source, j)
    truth, total = base.sum(2), base.sum(1)
    hit = base.diagonal(axis1=1, axis2=2)
    absent = truth[:, :C] == 0
    counts = np.stack([hit, total-hit, truth-hit], axis=1)[:, :, :C]
    data = train_gates(source[1], old["features"], spatial, area, counts)
    control(data, old, name, ref)
    actions = {}
    for key in ("macro", "joint"):
        use = pred[key]
        actions[key] = tuple(v[use] for v in (owner, d, c, raw, valid, won, lost))

    def apply(gate, weights, action="macro"):
        image, src, dst, n, nv, fix, harm = actions[action]
        active = gate[image, src] & gate[image, dst]
        def count(cls, amount):
            return np.bincount(image*C+cls, weights=active*amount,
                               minlength=100*C).reshape(100, C).astype(np.int64)
        correct, pixels = hit.copy(), total.copy()
        correct[:, :C] += count(dst, fix) - count(src, harm)
        pixels[:, :C] += count(dst, nv) - count(src, nv)
        after = area + count(dst, n) - count(src, n)
        check(np.array_equal(area >= 16, after >= 16) and np.all(pixels[:, :C] <= after)
              and np.all(correct >= 0) and np.all(correct <= pixels) and np.all(correct <= truth)
              and np.array_equal(pixels.sum(1), total.sum(1)), "Exchange invariants")
        v, alarms = evaluate(correct, truth, pixels, gate, weights)
        check(not (alarms & ~(absent & gate & (area >= 16))).any(), "Alarm envelope")
        return v, alarms

    results = {}
    for i, cap in enumerate(CAPS):
        gates = data["gates"][i]
        rows = np.zeros((len(SPLITS), len(MODELS), 1+len(FIELDS)))
        tracks, main = {}, {}
        for h, split in enumerate(gates):
            for m, gate in enumerate(split):
                key = MODELS[m]
                v, alarms = apply(gate, w if h == 0 else w[:1])
                rows[h, m] = [int(alarms.sum()), *[v[k][0] for k in FIELDS]]
                if h == 0:
                    tracks[key] = v
                    main[key] = summary(v, alarms, gate, truth)
                    if key in ("centered", "utility"):
                        data[f"alarms_{cap}_{key}"] = alarms
                    if key in NAMES:
                        anchor = ref["metrics"][str(cap)]["primary"][key]
                        check(alarms.sum() == anchor["alarms"], "R13 alarm drift")
                        for field in STATS:
                            same(ci(v[field]), anchor[field])
        delta = {a+"-"+b: diffs(tracks[a], tracks[b]) for a, b in PAIRS}
        ch = rows[:, MODELS.index("utility")] - rows[:, MODELS.index("centered")]
        jointly = (ch[:, 0] < 0) & (ch[:, 2] >= 0)
        details = dict(primary=main, contrasts=delta, split_rows=rows.tolist(),
                       split_mean=rows.mean(0).tolist(), utility_minus_centered=ch.tolist(),
                       improved_both=int(jointly.sum()))
        # Keep the R13 pre-spatial action and 22-column gate as a separate control.
        paired, values = {}, {}
        for key in ("dual40", "utility22"):
            gate = gates[0, MODELS.index(key)]
            v, alarms = apply(gate, w, "joint")
            paired[key] = summary(v, alarms, gate, truth)
            values[key] = v
        anchor = original["results"][str(cap)]["gates"]["dual40"]["arms"]["joint"]
        for field in FIELDS:
            same(values["dual40"][field][0], anchor[field])
        details["historical_joint"] = dict(arms=paired, delta=diffs(values["utility22"], values["dual40"]))
        if cap == 20:
            paired, values = {}, {}
            for key in ("centered", "utility"):
                n = gates[:, MODELS.index(key)].sum(0)
                gate = n >= 4
                v, alarms = apply(gate, w)
                check(np.all(alarms*4 <= n*absent), "Voting bound")
                paired[key] = summary(v, alarms, gate, truth)
                values[key] = v
            vote = votes["values"]["centered_four"]
            check(paired["centered"]["alarms"] == vote["alarms"], "Vote drift")
            for field in STATS:
                same(ci(values["centered"][field]), vote["metrics"][field])
            details["four_votes"] = dict(bound_percent=30, arms=paired,
                                         delta=diffs(values["utility"], values["centered"]))
        results[str(cap)] = details
        print(name, cap, "utility minus centered", delta["utility-centered"]["negative_fpr"],
              delta["utility-centered"]["positive_recall"], "joint wins", int(jointly.sum()), flush=True)
    return results, data


def run(verify):
    ref = read(SPATIAL/"metrics.json")
    votes = read(SPATIAL/"vote.json")
    old = read(PRIOR/"metrics.json")
    sources = {name: digest(Path(__file__).with_name(name+".py")) for name in
               ("round13_i1", "round13_i1_spatial", "round10_presence", "round12_joint")}
    check(votes["prior"] == digest(SPATIAL/"metrics.json") and ref["names"] == NAMES
          and ref["features"] == digest(SPATIAL/"features.npz") and ref["prior"] == digest(PRIOR/"metrics.json")
          and sources["round13_i1_spatial"] == ref["code"] and sources["round13_i1"] == old["code"]
          and sources["round10_presence"] == old["dual"] and RIDGE == 4 and SPLITS[0] == (1, 2),
          "Changed R13 protocol")
    source = load()
    x = features(source[0], source[5])
    report = dict(code=digest(Path(__file__)), design=digest(OUT/"design.json"),
                  sources=sources, spatial=digest(SPATIAL/"metrics.json"), vote=digest(SPATIAL/"vote.json"),
                  models=MODELS, columns=["alarms", *FIELDS], splits=np.asarray(SPLITS).tolist(),
                  caps=list(CAPS), ridge=RIDGE, seed=SEED, draws=DRAWS, profiles={})
    w = np.vstack([np.ones(100), np.random.default_rng(SEED).multinomial(100, np.full(100, .01), DRAWS)])
    archive = dict(fold=source[1])
    for j, name in enumerate(ROUTES):
        vals, data = route(source, j, x[j], w, ref["profiles"][name], votes["profiles"][name],
                           old["profiles"][name])
        report["profiles"][name] = vals
        archive.update({name+"_"+k: v for k, v in data.items()})
    file = OUT/"paired.npz"
    if verify:
        with np.load(file, allow_pickle=False) as z:
            same(archive, dict(z))
    else:
        with file.open("xb") as stream:
            np.savez_compressed(stream, **archive)
    report["paired"] = digest(file)
    if verify:
        same(report, read(OUT/"metrics.json"))
        print("PASS R15 utility fits, R13 gates and actions, three routes, six splits and paired intervals")
    else:
        write(OUT/"metrics.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("score", "verify"))
    run(p.parse_args().stage == "verify")
