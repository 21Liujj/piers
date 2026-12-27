"""Post hoc R13 index10 error attribution. Print JSON, using frozen ledgers only."""
import json
from round13_i1 import (ACTIONS, CAPS, C, DRAWS, GATES, OUT, ROUTES, SEED, STRIDE,
                        Path, check, ci, digest, load, np, read, same)

CLASSES = ("road", "sidewalk", "building", "wall", "fence", "pole", "traffic light",
           "traffic sign", "vegetation", "terrain", "sky", "person", "car")
WALL = CLASSES.index("wall")


def evidence():
    meta = read(OUT/"metrics.json")
    p = meta["profiles"]["index10"]
    check(meta["code"] == digest(Path(__file__).with_name("round13_i1.py"))
          and meta["design"] == digest(OUT/"design.json")
          and meta["actions"] == list(ACTIONS) and meta["gates"] == list(GATES)
          and (meta["seed"], meta["draws"]) == (SEED, DRAWS)
          and p["arrays"] == digest(OUT/"index10.npz"), "Changed R13 controls")
    ids, fold, _, _, _, _, offsets, delta, hist = load()
    start = 100*ROUTES.index("index10")
    edges = offsets[start:start+101]
    owner = np.repeat(np.arange(len(ids)), np.diff(edges))
    key = np.concatenate([np.cumsum(delta[a:b])-1 for a, b in zip(edges, edges[1:])])
    sig, pixel = np.divmod(key, STRIDE)
    pair = sig//800
    d, c = np.divmod(pair, C)
    context = (sig//32 % 25)*16 + pixel//4
    flags, rotated = sig//8 % 4, sig//2 % 4
    with np.load(OUT/"index10.npz", allow_pickle=False) as z:
        gate = z["gates"][CAPS.index(30), GATES.index("area80")]
        eligible = gate[owner, d] & gate[owner, c]
        book = z["30_area80"]
        choices = {"direct": flags == 2}
        for name, column in (("macro", context*4+flags), ("macro_sem", context),
                             ("macro_rotated", context*4+rotated), ("tp_refit", context*4+flags)):
            tables = np.unpackbits(np.stack([z[name+"_"+str(i)] for i in range(5)]), axis=2)
            choices[name] = tables[fold[owner], pair, column].astype(bool)
    outcomes = hist[edges[0]:edges[-1]]
    valid = outcomes[:, :13].sum(1).astype(np.int64)
    return (ids, owner, d, c, valid, outcomes, eligible,
            choices, book, p["results"]["30"]["gates"]["area80"], gate)


def audit(src, control, w):
    ids, owner, d, c, valid, outcomes, eligible, choices, book, reference, gate = src
    new, old = choices["macro"], choices[control]
    different = eligible & (new != old) & (valid > 0)
    # On each disagreement the two labels are the donor and challenger, in either order.
    before = np.where(old, c, d)[different]
    after = np.where(new, c, d)[different]
    rows = np.flatnonzero(different)
    gained = outcomes[rows, after].astype(np.int64)
    lost = outcomes[rows, before].astype(np.int64)
    mass, index = valid[different], owner[different]
    check(np.all(before != after) and np.all(gained+lost <= mass), "Outcome accounting")

    def group(cls, weights):
        return np.bincount(13*index+cls, weights=weights, minlength=len(ids)*13).astype(
            np.int64).reshape(len(ids), 13)

    fixed, harmed = group(after, gained), group(before, lost)
    dt = fixed-harmed
    df = group(after, mass-gained)-group(before, mass-lost)
    a = book[:, ACTIONS.index("macro")]
    b = book[:, ACTIONS.index(control)]
    same(a-b, np.stack([dt, np.zeros_like(dt), dt+df], axis=1))
    check(np.array_equal(a[:, :, C:], b[:, :, C:]), "Inactive classes")
    def alarms(z):
        return gate & (z[:, 1, :C] == 0) & (z[:, 2, :C] >= 16)
    check(np.array_equal(alarms(a), alarms(b)) and
          alarms(a).sum() == reference["arms"]["macro"]["alarms"], "Negative queries")

    def pool(x):
        tp, truth, predicted = (w @ x.reshape(len(ids), -1)).reshape(len(w), 3, 13).transpose(1, 0, 2)
        union = (truth+predicted-tp).clip(1)
        return tp/union, union

    current, union = pool(a)
    ref, _ = pool(b)
    change = 100*(current-ref)
    same(ci(change.mean(1)), reference["delta"]["macro-"+control]["miou13"])
    same(ci(w @ dt.sum(1)), reference["delta"]["macro-"+control]["correct13"])
    contributions = 100*(dt-ref[0]*df)/union[0]
    same(contributions.sum(0), change[0])
    images = contributions.mean(1)
    loo = []
    for counts in (a, b):
        tp, truth, pred = (counts.sum(0)-counts).transpose(1, 0, 2)
        loo.append(100*(tp/(truth+pred-tp).clip(1)).mean(1))
    shift = loo[0]-loo[1]
    classes = {}
    for k in range(C):
        classes[CLASSES[k]] = dict(iou_before=100*ref[0, k], iou_after=100*current[0, k],
            fixes=int(fixed[:, k].sum()), damage=int(harmed[:, k].sum()), dt=int(dt[:, k].sum()),
            df=int(df[:, k].sum()), delta_pp=ci(change[:, k]),
            images_pos_neg_tied=[int(np.sum(np.sign(contributions[:, k]) == sign)) for sign in (1,-1,0)])
    report = dict(diff_pixels=int(mass.sum()), fixes=int(gained.sum()), damage=int(lost.sum()),
                  third=int((mass-gained-lost).sum()), net=int(dt.sum()), delta_pp=ci(change.mean(1)),
                  loo_min_max=[float(shift.min()), float(shift.max())],
                  image_pp={key:float(v) for key,v in zip(ids, images)}, classes=classes)
    if control != "direct":
        return report

    # Exact, additive IoU decomposition at the observed pair of confusion matrices.
    k = WALL
    touches = (before == k) | (after == k)
    other = np.where(before == k, after, before)
    t = (after == k)*gained-(before == k)*lost
    f = (after == k)*(mass-gained)-(before == k)*(mass-lost)
    effect = 100*(t-ref[0, k]*f)/union[0, k]
    same(effect.sum(), change[0, k])
    # The opposing prediction can differ from ground truth when both policies err.
    added = outcomes[rows[after == k], :13].sum(0, dtype=np.int64)
    removed = outcomes[rows[before == k], :13].sum(0, dtype=np.int64)
    by_truth = added-removed
    check(by_truth[k] == t.sum() and by_truth.sum()-by_truth[k] == f.sum(), "Wall truth rows")

    def detail(keep):
        select = touches & keep
        return dict(pixels=int(mass[select].sum()), images=int(len(np.unique(index[select]))),
                    dt=int(t[select].sum()), df=int(f[select].sum()), pp=float(effect[select].sum()))
    report["wall"] = dict(
        true_positive_pp=float(100*t.sum()/union[0, k]),
        false_positive_pp=float(-100*ref[0, k]*f.sum()/union[0, k]),
        by_truth={name:dict(added=int(added[j]), removed=int(removed[j]), net=int(by_truth[j]))
                  for j,name in enumerate(CLASSES)},
        pairs={CLASSES[j]:detail(other == j) for j in range(C) if j != k},
        directions={name:{way:detail(action & (label == k)) for way, label in
                    (("into_wall", after), ("out_of_wall", before))}
                    for name, action in (("macro_only", new[different]), ("direct_only", old[different]))},
        image_pp={key:float(v) for key,v in zip(ids, contributions[:, k])})
    same(sum(v["pp"] for v in report["wall"]["pairs"].values()), change[0, k])
    same(sum(v["pp"] for row in report["wall"]["directions"].values() for v in row.values()),
         change[0, k])
    return report


if __name__ == "__main__":
    data = evidence()
    weights = np.vstack([np.ones(100), np.random.default_rng(SEED).multinomial(100, np.full(100,.01), DRAWS)])
    print(json.dumps({name:audit(data, name, weights)
                      for name in ("direct", "macro_sem", "macro_rotated", "tp_refit")},
                     indent=2, allow_nan=False))
