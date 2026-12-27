"""Single post hoc fallback experiment on index10, target 30%, area80. Print JSON."""
import json
from round13_i1 import (ACTIONS, CAPS, C, DRAWS, GATES, OUT, ROUTES, SEED, STRIDE, Path,
                        calibrate, check, ci, digest, dimensions, evaluate, load, np, read,
                        same, table)

N = 100
K = C*C


def retain(rows, order, direct, delta):
    """One pair at a time. Require positive pooled mIoU gain even after any one image deletion."""
    check(len(rows) == len(set(rows)) == 80 and set(rows) == set(order), "Inner coverage")

    def sums(values):
        total = values.sum(0, keepdims=True)
        return np.concatenate([total, total-values], 0)

    tp, truth, pred = sums(direct[rows]).transpose(1, 0, 2)
    union = truth+pred-tp
    diff = sums(delta[rows])
    gain = np.zeros((len(rows)+1, K))
    for j, cls in enumerate(np.divmod(np.arange(K), C)):
        t, u = tp[:, cls], union[:, cls]
        t1, u1 = t+diff[:, j, :], u+diff[:, 2+j, :]
        check(np.all((t1 >= 0) & (t1 <= u1)), "Invalid one-pair replacement")
        gain += t1/u1.clip(1)-t/u.clip(1)
    return (gain > 0).all(0)


def experiment(return_policy=False):
    meta = read(OUT/"metrics.json")
    record = meta["profiles"]["index10"]
    check(meta["code"] == digest(Path(__file__).with_name("round13_i1.py"))
          and meta["design"] == digest(OUT/"design.json")
          and record["arrays"] == digest(OUT/"index10.npz")
          and meta["actions"] == list(ACTIONS) and meta["gates"] == list(GATES), "R13 archive")
    source = load()
    _, fold, _, _, _, _, offsets, delta, _ = source
    j = ROUTES.index("index10")
    base, area, owner, d, c, raw, valid, won, lost, pred, arrays = dimensions(source, j)
    edges = offsets[100*j:100*j+101]
    code = np.concatenate([np.cumsum(delta[a:b])-1 for a,b in zip(edges, edges[1:])])
    sig, pixel = np.divmod(code, STRIDE)
    key = d*C+c
    context = ((sig//32 % 25)*16 + pixel//4)*4 + sig//8 % 4
    check(np.array_equal(key, sig//800) and np.array_equal(pred["direct"], sig//8 % 4 == 2),
          "Wrong context")
    truth = base.sum(2)
    with np.load(OUT/"index10.npz", allow_pickle=False) as saved:
        for name, value in arrays.items():
            same(value, saved[name])
        gate = saved["gates"][CAPS.index(30), GATES.index("area80")]
        archive = saved["30_area80"]
    active = gate[owner,d] & gate[owner,c]
    direct, macro = pred["direct"], pred["macro"]

    def margins(move):
        def per_class(cls, values):
            return np.bincount(owner[move]*13+cls[move], weights=values[move],
                               minlength=N*13).reshape(N, 13).astype(np.int64)
        tp = base.diagonal(axis1=1, axis2=2)+per_class(c, won)-per_class(d, lost)
        count = base.sum(1)+per_class(c, valid)-per_class(d, valid)
        check(np.all((tp >= 0) & (tp <= count) & (tp <= truth))
              and np.array_equal(count.sum(1), truth.sum(1)), "Pixel conservation")
        return np.stack([tp, truth, count], 1)

    masks = []
    for outer in range(5):
        train = fold != outer
        inner_direct = np.zeros(len(owner), bool)
        inner_macro = np.zeros(len(owner), bool)
        held = []
        for inner in range(5):
            if inner == outer:
                continue
            fit = train & (fold != inner)
            test = fold == inner
            check(fit.sum() == 60 and test.sum() == 20 and not (fit & test).any(), "Inner split")
            held.extend(np.flatnonzero(test))
            pooled = base[fit].sum(0)
            tp = pooled.diagonal()[:C]
            union = (pooled.sum(0)+pooled.sum(1))[:C]-tp
            check(union.min() > 0, "Missing training class")
            policy, _ = table(key, valid, won, lost, context, 1600, fit[owner], union, tp/union)
            cut = calibrate(area[fit], area[fit], truth[fit, :C] == 0, 30, True)[0]
            allow = test[:, None] & (area >= 16) & (area > cut)
            eligible = allow[owner, d] & allow[owner, c]
            inner_direct[eligible] = direct[eligible]
            inner_macro[eligible] = policy[key[eligible], context[eligible]]
        # Delta columns are donor TP, challenger TP, donor FP and challenger FP.
        where = inner_direct != inner_macro
        sign = np.where(inner_macro[where], 1, -1)
        def count(value):
            return np.bincount(owner[where]*K+key[where], weights=sign*value[where],
                               minlength=N*K).reshape(N,K).astype(np.int64)
        changes = np.stack([-count(lost), count(won), -count(valid-lost), count(valid-won)], 1)
        masks.append(retain(np.flatnonzero(train), held, margins(inner_direct), changes))
    masks = np.stack(masks)
    use = masks[fold[owner], key]
    fallback = np.where(use, macro, direct)
    arms = dict(direct=direct, macro=macro, pair=fallback)
    w = np.vstack([np.ones(N), np.random.default_rng(SEED).multinomial(N, np.full(N, .01), DRAWS)])
    scores, report = {}, {}
    ref = record["results"]["30"]["gates"]["area80"]
    for name, action in arms.items():
        move = active & action
        rows = margins(move)
        if name in ACTIONS:
            same(rows, archive[:, ACTIONS.index(name)])
        tp, y, size = rows.transpose(1,0,2)
        result, alarms = evaluate(tp, y, size, gate, w)
        if name == "direct":
            expected = alarms
        check(np.array_equal(alarms, expected), "Alarm membership changed")
        if name in ACTIONS:
            same({k:float(v[0]) for k,v in result.items()},
                 {k:ref["arms"][name][k] for k in result})
        pooled = w @ tp
        per_class = 100*pooled/(w @ (y+size)-pooled).clip(1)
        same(per_class.mean(1), result["miou13"])
        report[name] = dict(**{k:float(v[0]) for k,v in result.items()},
                            alarms=int(alarms.sum()), raw_swaps=int(raw[move].sum()),
                            valid_swaps=int(valid[move].sum()), iou=per_class[0].tolist(),
                            class_tp=tp.sum(0).tolist(), class_fp=(size-tp).sum(0).tolist())
        scores[name] = dict(**result, iou=per_class)
    for name in ("direct", "macro"):
        change = {k:ci(scores["pair"][k]-scores[name][k]) for k in scores[name] if k != "iou"}
        change["iou"] = [ci(v) for v in (scores["pair"]["iou"]-scores[name]["iou"]).T]
        diff = active & (fallback != arms[name])
        fixes = int(np.where(fallback, won, lost)[diff].sum())
        harms = int(np.where(fallback, lost, won)[diff].sum())
        same(fixes-harms, change["correct13"][0])
        report["pair-"+name] = dict(delta=change, fixes=fixes, damage=harms,
                                    changed=int(valid[diff].sum()))
    report["selection"] = dict(accepted=masks.sum(1).tolist(), possible=C*(C-1),
                               pairs=[np.flatnonzero(m).tolist() for m in masks],
                               encoding="donor * 11 + challenger", inner_models=20,
                               decision_bits_per_fold=K, packed_bytes_per_fold=int(np.packbits(masks[0]).size))
    if return_policy:
        return report, dict(**arms, semantic=pred["macro_sem"]), owner, d, c, margins, w
    return report


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2, allow_nan=False))
