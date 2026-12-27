"""Exact joint IoU increments on inner out-of-fold labels. CPU only: score or verify."""
import argparse
import os
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"

from round13_i1 import (ACTIONS, CAPS, C, DRAWS, GATES, OUT as PRIOR, ROOT, ROUTES, SEED,
                        STRIDE, Path, calibrate, check, ci, digest, dimensions, evaluate,
                        load, np, predict, read, same, table, write)
from round13_i1_pair import retain
from round13_i1_spatial import NAMES, OUT as SPACE, SPLITS, features

OUT = ROOT/"results/round15/i1_joint"
GATE = ["area30", "area20", "centered_four"]
ARMS = ["direct", "macro", "pair_fixed", "joint_fixed", "pair", "joint"]
PAIRS = [("joint", "pair"), ("joint", "macro"), ("joint", "direct"),
         ("joint_fixed", "pair_fixed"), ("joint", "joint_fixed"), ("joint", "pair_fixed")]
K = C*C


def joint(rows, initial, changes):
    """Each entry of the running state is an entire sample or a single deletion."""
    def pools(z):
        x = z[rows]
        full = x.sum(0, keepdims=True)
        return np.concatenate([full, full-x])

    tp, truth, area = pools(initial).transpose(1, 0, 2)
    union = truth+area-tp
    delta = pools(changes)
    classes = np.divmod(np.arange(K), C)
    used = np.zeros(K, bool)
    trace = np.zeros((K, 2))
    start = (tp/union.clip(1)).mean(1)
    independent = retain(rows, rows, initial, changes)
    for step in range(K):
        gain = np.zeros((len(rows)+1, K))
        for side, cls in enumerate(classes):
            t, u = tp[:, cls], union[:, cls]
            tn = t + delta[:, side]
            un = u + delta[:, 2+side]
            # Empty unions contribute zero. Integer cross products eliminate cancellation
            # on unmodified labels. All counts are bounded by 80*400*2048.
            u, un = u.clip(1), un.clip(1)
            gain += (tn*u-t*un)/(u*un)
        lower = gain.min(0)
        if step == 0:
            check(np.array_equal(lower > 0, independent), "First step differs from R13")
        lower[used] = -np.inf
        pick = int(lower.argmax())
        if lower[pick] <= 0:
            break
        check(classes[0][pick] != classes[1][pick], "Self exchange")
        used[pick] = True
        before = (tp/union.clip(1)).mean(1)
        for side, cls in enumerate(classes):
            tp[:, cls[pick]] += delta[:, side, pick]
            union[:, cls[pick]] += delta[:, 2+side, pick]
        after = (tp/union.clip(1)).mean(1)
        np.testing.assert_allclose(after-before, gain[:, pick]/13, atol=1e-14, rtol=0)
        check(np.all(after > before) and np.all((tp >= 0) & (tp <= truth) & (truth <= union)),
              "Invalid accepted move")
        trace[pick] = [step+1, 100*lower[pick]/13]
    final = 100*((tp/union.clip(1)).mean(1)-start)
    check(final.min()+1e-10 >= trace[:, 1].sum(), "Training gain lower bound")
    return np.stack([independent, used]), trace, final


def counterexample():
    """Exact conflict from the R14 proof: both independent edits pass. Only one can be kept."""
    h = np.zeros((13, 13), int)
    h[0, 1:4] = [1, 1, 3]
    h[1, [1, 3]] = h[2, [2, 3]] = [2, 2]
    h[3, 3] = 1
    start = 20*np.stack([h.diagonal(), h.sum(1), h.sum(0)])
    change = np.zeros((80, 4, K), np.int64)
    change[:, :, C] = change[:, :, 2*C] = [-20, 20, -20, 20]
    chosen, _, final = joint(np.arange(80), np.repeat(start[None], 80, 0), change)
    check(np.array_equal(np.flatnonzero(chosen[0]), [C, 2*C])
          and np.array_equal(np.flatnonzero(chosen[1]), [C]), "Counterexample")
    same(final, np.full(81, 100*(1/6-.15)/13))
    return dict(independent_pp=100*(2/7-.30)/13, joint_pp=float(final[0]))


def inner_gates(fit, hold, area, z, counts):
    """No target of hold or the outer fold is available to any score fit or calibration."""
    good = area[hold] >= 16
    neg = counts[:, 0]+counts[:, 2] == 0
    masks = []
    for cap in (30, 20):
        cut = calibrate(area[fit], area[fit], neg[fit], cap, True)[0]
        masks.append(good & (area[hold] > cut))
    blocks = np.random.default_rng(SEED).permutation(np.flatnonzero(fit)).reshape(4,15)
    votes = np.zeros_like(good, dtype=int)
    for a,b in SPLITS:
        cal = np.zeros(len(area), bool)
        cal[blocks[[a-1, b-1]].ravel()] = True
        train = fit & ~cal
        check(cal.sum() == train.sum() == 30 and not np.any(cal & ~fit), "Centered split")
        _, score, _, _ = predict(z, train, counts[train])
        score = score.round(7)
        cut = calibrate(score[cal], area[cal], neg[cal], 20, True)[0]
        votes += good & (score[hold] > cut)
    return np.stack([*masks, votes >= 4])


def fit_tables(fold, base, area, z, owner, key, ctx, valid, won, lost, direct, margins):
    tp = base.diagonal(axis1=1, axis2=2)
    counts = np.stack([tp, base.sum(1)-tp, base.sum(2)-tp], 1)[:, :, :C]
    d, c = np.divmod(key, C)
    choices = np.zeros((3, 5, 2, K), bool)
    logs = np.zeros((3, 5, K, 2))
    gains = np.zeros((3, 5, 81))
    for outer in range(5):
        train = fold != outer
        gates = np.zeros((3, len(fold), C), bool)
        macro = np.zeros_like(direct)
        for inner in range(5):
            if inner == outer:
                continue
            hold = fold == inner
            fit = train & ~hold
            check(fit.sum() == 60 and hold.sum() == 20, "Nested split")
            gates[:, hold] = inner_gates(fit, hold, area, z, counts)
            m = base[fit].sum(0)
            correct = m.diagonal()[:C]
            union = (m.sum(0)+m.sum(1))[:C]-correct
            check(union.min() > 0, "Empty training class")
            policy, _ = table(key, valid, won, lost, ctx, 1600, fit[owner], union, correct/union)
            selected = hold[owner]
            macro[selected] = policy[key[selected],ctx[selected]]
        check(not gates[:, ~train].any(), "Outer fold entered inner predictions")
        for g, mask in enumerate(gates):
            use = mask[owner,d] & mask[owner,c]
            where = use & (direct != macro)
            index = owner[where]*K+key[where]
            sign = np.where(macro[where], 1, -1)
            def agg(value):
                return np.bincount(index, weights=sign*value[where],
                                   minlength=len(fold)*K).reshape(-1,K).astype(np.int64)
            changes = np.stack([-agg(lost), agg(won), -agg(valid-lost), agg(valid-won)], 1)
            res = joint(np.flatnonzero(train), margins(use & direct), changes)
            choices[g,outer], logs[g,outer], gains[g,outer] = res
    return choices, logs, gains


def route(src, j, x, w, old, spatial, combined):
    name = ROUTES[j]
    _, fold, _, _, _, _, offsets, delta, _ = src
    base, area, owner, d, c, raw, valid, won, lost, pred, arrays = dimensions(src,j)
    z = np.concatenate([arrays["features"], x[:, :, :9], x[:, :, 16:17]], 2)
    saved, score_file = PRIOR/(name+".npz"), SPACE/(name+".npz")
    check(digest(saved) == old["profiles"][name]["arrays"]
          and digest(score_file) == spatial["profiles"][name]["arrays"], "Gate files changed")
    with np.load(saved, allow_pickle=False) as controls, np.load(score_file, allow_pickle=False) as scores:
        for field,value in arrays.items():
            same(value, controls[field])
        votes = scores["gates"][CAPS.index(20), :, NAMES.index("centered")].sum(0)
        gates = [arrays["gates"][CAPS.index(i), GATES.index("area80")] for i in (30,20)]
        gates.append(votes >= 4)
        previous = [controls[str(i)+"_area80"] for i in (30,20)]
    edges = offsets[100*j:100*j+101]
    codes = np.concatenate([np.cumsum(delta[a:b])-1 for a,b in zip(edges, edges[1:])])
    sig, pixel = np.divmod(codes, STRIDE)
    ctx = ((sig//32 % 25)*16 + pixel//4)*4 + sig//8 % 4
    key = d*C+c
    check(np.array_equal(key, sig//800) and np.array_equal(pred["direct"], sig//8 % 4 == 2),
          "Contests changed")
    truth = base.sum(2)
    def margins(move):
        def count(cls, values):
            return np.bincount(owner[move]*13+cls[move], weights=values[move],
                               minlength=1300).reshape(100,13).astype(np.int64)
        a = base.diagonal(axis1=1, axis2=2)+count(c,won)-count(d,lost)
        p = base.sum(1)+count(c,valid)-count(d,valid)
        check(np.all((a >= 0) & (a <= p) & (a <= truth)) and np.array_equal(p.sum(1), truth.sum(1)),
              "Pixel conservation")
        return np.stack([a, truth, p], 1)

    direct, macro = pred["direct"], pred["macro"]
    choices, trace, gains = fit_tables(fold, base, area, z, owner, key, ctx, valid, won, lost,
                                      direct, margins)
    if name == "index10":
        check([np.flatnonzero(r).tolist() for r in choices[0,:,0]] ==
              combined["reference"]["selection"]["pairs"], "Original R13 selection")
    summary, book = {}, []
    for g, mask in enumerate(gates):
        active = mask[owner,d] & mask[owner,c]
        arms = dict(direct=direct, macro=macro)
        for label,b,i in (("pair_fixed",0,0), ("joint_fixed",0,1), ("pair",g,0), ("joint",g,1)):
            arms[label] = np.where(choices[b,fold[owner],i,key], macro, direct)
        metrics, values, rows = {}, {}, []
        for method in ARMS:
            move = active & arms[method]
            m = margins(move)
            rows.append(m)
            if g < 2 and method in ("direct","macro"):
                same(m, previous[g][:,ACTIONS.index(method)])
            a,y,p = m.transpose(1,0,2)
            v, alarm = evaluate(a,y,p,mask,w)
            if method == "direct":
                reference = alarm
            check(np.array_equal(alarm,reference), "Changed alarm set")
            v["wall"] = 100*(w@a[:,3])/(w@(y[:,3]+p[:,3]-a[:,3])).clip(1)
            if name == "index10" and g == 2 and method in ("direct","macro","pair_fixed"):
                prior = combined["results"]["centered_four_"+method.split("_")[0]]["metrics"]
                same({k:ci(v[k]) for k in prior}, prior)
            if name == "index10" and g == 0 and method in ("direct","macro","pair"):
                for k in ("miou13","positive_recall","correct13","mask11"):
                    same(v[k][0], combined["reference"][method][k])
            metrics[method] = v
            values[method] = dict(miou13=float(v["miou13"][0]), recall=float(v["positive_recall"][0]),
                                  wall=float(v["wall"][0]), mask11=float(v["mask11"][0]),
                                  swaps=int(raw[move].sum()), correct=int(v["correct13"][0]))
        diffs = {}
        for a,b in PAIRS:
            where = active & (arms[a] != arms[b])
            fix = int(np.where(arms[a],won,lost)[where].sum())
            harm = int(np.where(arms[a],lost,won)[where].sum())
            change = {k:ci(metrics[a][k]-metrics[b][k]) for k in
                      ("miou13","positive_recall","mask11","wall","correct13")}
            same(change["correct13"][0], fix-harm)
            diffs[a+"-"+b] = dict(**change, fixed=fix, harmed=harm, changed=int(valid[where].sum()))
        summary[GATE[g]] = dict(alarms=int(reference.sum()), values=values, delta=diffs,
            accepted=choices[g].sum(-1).tolist(),
            pair_flips=int((choices[g,:,0] != choices[g,:,1]).sum()),
            minimum_training_gain_pp=gains[g].min(1).tolist())
        book.append(np.stack(rows))
        print(name, GATE[g], "joint-pair", diffs["joint-pair"]["miou13"], flush=True)
    return summary, dict(gates=np.stack(gates), decisions=choices, trace=trace,
                         training=gains, margins=np.stack(book))


def run(verify):
    old, spatial, combined = read(PRIOR/"metrics.json"), read(SPACE/"metrics.json"), read(SPACE/"combined.json")
    check(combined["pair_code"] == digest(Path(__file__).with_name("round13_i1_pair.py"))
          and old["code"] == digest(Path(__file__).with_name("round13_i1.py"))
          and spatial["code"] == digest(Path(__file__).with_name("round13_i1_spatial.py"))
          and spatial["features"] == digest(SPACE/"features.npz")
          and spatial["prior"] == digest(PRIOR/"metrics.json"), "R13 controls")
    src = load()
    x = features(src[0], src[5])
    w = np.vstack([np.ones(100), np.random.default_rng(SEED).multinomial(100, np.full(100, .01), DRAWS)])
    report = dict(code=digest(Path(__file__)), design=digest(OUT/"design.json"),
                  spatial=digest(SPACE/"metrics.json"), combined=digest(SPACE/"combined.json"),
                  gates=GATE, arms=ARMS, profiles={}, seed=SEED, draws=DRAWS, test=counterexample())
    arrays = dict(ids=np.asarray(src[0]), fold=src[1])
    for j, profile in enumerate(ROUTES):
        value, ledger = route(src,j,x[j],w,old,spatial,combined)
        report["profiles"][profile] = value
        arrays.update({profile+"_"+k:v for k,v in ledger.items()})
    path = OUT/"paired.npz"
    if verify:
        with np.load(path, allow_pickle=False) as prior:
            check(set(prior.files) == set(arrays), "Archive layout")
            for key, data in arrays.items():
                if data.dtype.kind == "f":
                    same(data,prior[key])
                else:
                    check(np.array_equal(data,prior[key]), "Archive drift "+key)
    else:
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
    report["paired"] = digest(path)
    if verify:
        same(report, read(OUT/"metrics.json"))
        print("PASS nested gates, joint order, per-image ledgers and paired differences")
    else:
        write(OUT/"metrics.json",report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score","verify"), default="verify", nargs="?")
    run(parser.parse_args().stage == "verify")
