"""CPU audit of the I1 derivations. No inputs beyond the archived counts, no writes."""
import json
from round13_i1 import (C, CAPS, DRAWS, OUT, ROUTES, SEED, calibrate, check, ci, digest,
                        dimensions, evaluate, load, np, predict, read, same, table)
from round13_i1_pair import retain
from round13_i1_spatial import OUT as SPACE, NAMES, SPLITS, features


def utility():
    p, r, penalty = np.meshgrid([.02, .36, .62, .97], [.03, .4, .91], [.1, .7, 2.3])
    score = np.log(p)-np.log1p(-p)+np.log(r)
    advantage = p*r-penalty*(1-p)
    check(np.array_equal(score > np.log(penalty), advantage > 0), "Lagrangian inequality")
    # A higher existence probability can accompany worse conditional coverage.
    value = np.array([.8*.1-.7*.2, .6*.9-.7*.4])
    check(value[0] < 0 < value[1], "Presence ranking counterexample")
    return dict(grid_size=int(p.size), high_low_presence_advantage=value.tolist())


def excess():
    """Average over all ways to hold one image out of a fixed multiset."""
    def test(scores, area, neg, cap, crc):
        predictions = []
        for k in range(len(scores)):
            other = np.arange(len(scores)) != k
            cut, absent, accepted, budget = calibrate(scores[other], area[other], neg[other], cap, crc)
            here = int(((scores[k] > cut) & (area[k] >= 16) & neg[k]).sum())
            predictions.append(here)
            if crc:
                check((accepted+here)*100 <= cap*(absent+int(neg[k].sum())), "Augmented constraint")
                if budget < 0:
                    check(accepted == here == 0, "Infeasible fallback")
        if crc:
            check(sum(predictions)*100 <= cap*neg.sum(), "Mean excess")
        return int(sum(predictions))

    rng = np.random.default_rng(14)
    for n in range(2, 22):
        shape = (n, C)
        scores = rng.integers(-3, 8, shape)
        area = rng.integers(0, 70, shape)
        neg = rng.random(shape) < rng.uniform(.1, .9)
        for cap in CAPS:
            test(scores, area, neg, cap, True)
    # All eleven classes tie within each panorama, while the six images are ranked.
    scores = np.repeat(np.arange(6)[:, None], C, 1)
    area = np.full_like(scores, 16)
    neg = area >= 16
    counts = [test(scores, area, neg, 20, use_crc) for use_crc in (False, True)]
    check(counts == [22, 11], "Empirical threshold counterexample")
    return dict(exchangeable_checks=40, alarm_counts_empirical_crc=counts, negatives=int(neg.sum()))


def votes():
    patterns = (np.arange(64)[:, None] >> np.arange(6)) & 1
    n = patterns.sum(1)
    for k in (4, 5, 6):
        check(np.all(k*(n >= k) <= n), "Vote bound")
    # Ten equiprobable cases. Every voter errs on two, four votes err on three.
    example = np.zeros((10, 6), int)
    example[:3] = [[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 1, 1], [0, 0, 1, 1, 1, 1]]
    same(example.mean(0), np.full(6, .2))
    rate = float((example.sum(1) >= 4).mean())
    same(rate, .3)
    return dict(binary_patterns=len(patterns), per_voter=.2, four_vote=rate)


def geometry():
    rng = np.random.default_rng(1234)
    for width in (2, 7, 23, 64):
        a, b = rng.integers(0, 2, (2, 11, width))
        a[0] = b[0] = 1
        overlap = np.array([(a*np.roll(b, k, axis=1)).sum() for k in range(width)])
        null = a.sum(1) @ b.sum(1)/width
        same(overlap.mean(), null)
        centered = [m-m.mean(1, keepdims=True) for m in (a, b)]
        z, t = centered
        denom = max(1., np.linalg.norm(z)*np.linalg.norm(t))
        corr = (overlap-null)/denom
        same(corr, np.array([(z*np.roll(t, k, axis=1)).sum()/denom for k in range(width)]))
        same(corr.mean(), 0.)
        check(np.abs(corr).max() <= 1+1e-12, "Correlation range")
    # A perfect match of constant rows contains no longitudinal information.
    flat = np.array([[1, 1, 1, 1], [0, 0, 0, 0]])
    same((flat*flat).sum()-flat.sum(1) @ flat.sum(1)/4, 0.)
    return dict(widths=[2, 7, 23, 64], constant_row_dice=1, constant_row_rho=0)


def pixel_rule():
    # Two independent contexts for pair 0 -> 1, another pair and one excluded test row.
    j = np.array([1, 1, 2, 1])
    u = np.array([0, 1, 0, 0])
    hist = np.array([[6, 2, 2], [1, 7, 2], [1, 3, 4], [0, 10000, 0]])
    train = np.arange(len(j)) < 3
    sizes = np.arange(C)+2.
    iou = np.linspace(.1, .8, C)
    choose, micro = table(j, hist.sum(1), hist[:, 0], hist[:, 1], u, 2, train, sizes, iou)
    for state in (0, 1):
        total = hist[train & (u == state)].sum(0)
        pooled = (1+total)/(total.sum()+3)
        q = (hist[state]+256*pooled)/(hist[state].sum()+256)
        same(q.sum(), 1.)
        qc, qd, _ = q
        target = (qc-iou[1]*(1-qc))/sizes[1]-(qd-iou[0]*(1-qd))/sizes[0]
        check(choose[1, state] == (target > 0) and micro[1, state] == (qc > qd), "Table decision")

    rng = np.random.default_rng(2026)
    t = rng.integers(5, 50, 200)
    u = t+rng.integers(4, 30, 200)
    a, b = rng.integers(-2, 3, (2, 200))
    exact = (t+a)/(u+b)-t/u
    first = (a-t/u*b)/u
    same(exact, (a-t/u*b)/(u+b))
    same(exact-first, -first*b/(u+b))
    step = 1.e-5
    same(first, ((t+step*a)/(u+step*b)-(t-step*a)/(u-step*b))/(2*step))
    # Third-class truth. A donor FP moves to the challenger. Both labels are wrong.
    linear = 1/4-1/3
    actual = (1/1-1/2)+(3/4-3/3)
    check(linear < 0 < actual, "Sign reversal")
    return dict(iou_identities=len(t), two_class_sum_linear=linear, two_class_sum_exact=actual)


def pair_conflict():
    # Class 0 is the challenger, classes 1 and 2 the donors. Class 3 collects misses.
    h = np.zeros((13, 13), int)
    h[0, 1:4] = [1, 1, 3]
    h[1, [1, 3]] = h[2, [2, 3]] = [2, 2]
    h[3, 3] = 1
    base = np.stack([h.diagonal(), h.sum(1), h.sum(0)])
    counts = np.repeat((20*base)[None], 80, 0)
    change = np.zeros((80, 4, C*C), int)
    for d in (1, 2):
        change[:, :, C*d] = [-20, 20, -20, 20]
    indices = np.arange(80)
    chosen = retain(indices, indices, counts, change)
    check(np.array_equal(np.flatnonzero(chosen), [C, 2*C]), "One-pair decisions")
    def value(donors):
        m = h.copy()
        for d in donors:
            m[[0, d], d] -= 1
            m[[0, d], 0] += 1
        t = m.diagonal()
        return float((t/(m.sum(0)+m.sum(1)-t).clip(1)).mean())
    single, joint = value([1])-value([]), value([1, 2])-value([])
    check(single > 0 > joint, "Interaction counterexample")
    return dict(single_pair_miou_pp=100*single, two_pairs_miou_pp=100*joint)


def archive():
    """Refit all centered scores and check the four-, five- and six-vote macro paths."""
    src = load()
    ids, fold = src[:2]
    j = ROUTES.index("index10")
    base, area, owner, d, c, raw, valid, won, lost, pred, arrays = dimensions(src, j)
    main = read(OUT/"metrics.json")
    spatial = read(SPACE/"metrics.json")
    vote = read(SPACE/"vote.json")
    check(main["profiles"]["index10"]["arrays"] == digest(OUT/"index10.npz")
          and spatial["profiles"]["index10"]["arrays"] == digest(SPACE/"index10.npz")
          and spatial["features"] == digest(SPACE/"features.npz")
          and vote["prior"] == digest(SPACE/"metrics.json"), "Historical archive")
    with np.load(OUT/"index10.npz", allow_pickle=False) as saved:
        for name, value in arrays.items():
            same(value, saved[name])
    x = features(ids, src[5])[j]
    z = np.concatenate([arrays["features"], x[:, :, :9], x[:, :, 16:17]], axis=2)
    check(z.shape == (100, 11, 32) and np.max(np.abs(z[:, :, -1])) <= 1+1e-6, "Features")
    tp, truth, total = base.diagonal(axis1=1, axis2=2), base.sum(2), base.sum(1)
    prior = np.stack([tp, total-tp, truth-tp], 1)[:, :, :C]
    neg = truth[:, :C] == 0
    check(neg.sum() == 231, "Absent queries")
    model, cap = NAMES.index("centered"), CAPS.index(20)
    with np.load(SPACE/"index10.npz", allow_pickle=False) as saved:
        ref_score = saved["scores"][:, model]
        ref_cut = saved["calibration"][cap, :, model]
        ref_gate = saved["gates"][cap, :, model]
    gates = np.zeros_like(ref_gate)
    for k in range(5):
        test = fold == k
        for h, (a, b) in enumerate(SPLITS):
            cal = (fold == (k+a)%5) | (fold == (k+b)%5)
            fit = ~(cal | test)
            check((fit.sum(), cal.sum(), test.sum()) == (40, 40, 20), "Split")
            _, score, _, _ = predict(z, fit, prior[fit])
            score = score.round(7)
            same(score[test], ref_score[h, test])
            cut = calibrate(score[cal], area[cal], neg[cal], 20, True)
            same(cut, ref_cut[h, k])
            gates[h, test] = (area[test] >= 16) & (score[test] > cut[0])
    check(np.array_equal(gates, ref_gate), "Vote inputs")
    v = gates.sum(0)
    w = np.vstack([np.ones(100), np.random.default_rng(SEED).multinomial(100, np.full(100, .01), DRAWS)])
    result = {}
    for k, rule in ((4, "four"), (5, "five"), (6, "all")):
        gate = v >= k
        move = pred["macro"] & gate[owner, d] & gate[owner, c]
        def count(cls, values):
            return np.bincount(owner[move]*13+cls[move], weights=values[move],
                               minlength=1300).reshape(100, 13).astype(np.int64)
        now = area+(count(c, raw)-count(d, raw))[:, :C]
        check(np.array_equal(now >= 16, area >= 16), "Support conservation")
        hits = tp+count(c, won)-count(d, lost)
        pixels = total+count(c, valid)-count(d, valid)
        metrics, alarms = evaluate(hits, truth, pixels, gate, w)
        ref = vote["profiles"]["index10"]["values"]["centered_"+rule]
        same({name:ci(metrics[name]) for name in ref["metrics"]}, ref["metrics"])
        check((k*alarms <= neg*v).all() and alarms.sum() == ref["alarms"]
              and k*ref["risk_bound_percent"] == 120, "Empirical vote ledger")
        result[rule] = dict(alarms=int(alarms.sum()), negative_queries=int(neg.sum()),
                            recall=float(metrics["positive_recall"][0]), miou=float(metrics["miou13"][0]))
    return dict(score_fits=5*len(SPLITS), decisions=int(gates.size), paths=result)


if __name__ == "__main__":
    records = {fn.__name__:fn() for fn in
               (utility, excess, votes, geometry, pixel_rule, pair_conflict, archive)}
    print(json.dumps(dict(status="PASS", checks=records), allow_nan=False, indent=2))
