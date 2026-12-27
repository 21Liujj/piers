"""Print class costs of the frozen 32-dimensional index10 gate. No fitting or writes."""
from round13_i1_errors import CLASSES, evidence, ACTIONS
from round15_i1_utility import OUT, MODELS, C, read, digest, check, np, same, evaluate


def main():
    report = read(OUT/"metrics.json")
    ref = report["profiles"]["index10"]["20"]
    path = OUT/"paired.npz"
    check(report["paired"] == digest(path) and report["models"] == MODELS and
          report["splits"][0] == [1, 2] and len(report["splits"]) == 6, "R15 protocol")
    k = MODELS.index("centered")
    with np.load(path, allow_pickle=False) as z:
        gates = z["index10_gates"][report["caps"].index(20), :, k]
        alarms = z["index10_alarms_20_centered"]
    _, owner, src, dst, mass, cells, _, choice, book, _, _ = evidence()
    tp, truth, pred = book[:, ACTIONS.index("unchanged")].astype(np.int64).transpose(1, 0, 2)
    positive = truth[:, :C] > 0
    ix = np.arange(len(owner))
    gate = gates[0]
    rows = []
    for h, g in enumerate(gates):
        active = choice["macro"] & g[owner, src] & g[owner, dst]
        def group(cls, quantity):
            return np.bincount(owner*C+cls, weights=active*quantity,
                               minlength=100*C).reshape(100, C).astype(np.int64)
        final = tp.copy()
        pixels = pred.copy()
        final[:, :C] += group(dst, cells[ix, dst]) - group(src, cells[ix, src])
        pixels[:, :C] += group(dst, mass) - group(src, mass)
        v, alarm = evaluate(final, truth, pixels, g, np.ones((1, 100)))
        expected = ref["split_rows"][h][k]
        same([int(alarm.sum())]+[float(v[f][0]) for f in report["columns"][1:]], expected)
        rows.append(alarm)
        if h == 0:
            same(alarm, alarms)
            recall = final[:, :C]*gate/truth[:, :C].clip(1)
            alarm_pixels = pixels[:, :C]*alarm
    persistent = np.logical_and.reduce(rows)
    missed = positive & ~gate
    recoverable = missed & (tp[:, :C] > 0)
    lost = missed*tp[:, :C]/truth[:, :C].clip(1)
    check((positive.sum(), alarms.sum()) == (869, 25), "Query counts")
    print("class | absent | alarms | all6 | alarm-pixels | positive | denied | denied-hit | recall% | lost-pp")
    for j, name in enumerate((*CLASSES[:C], "total")):
        s = slice(None) if j == C else j
        values = [int(a[:, s].sum()) for a in (~positive, alarms, persistent, alarm_pixels,
                                                  positive, missed, recoverable)]
        r = 100*recall[:, s].sum()/positive[:, s].sum()
        cost = 100*lost[:, s].sum()/positive.sum()
        print(name, *values, f"{r:.3f}", f"{cost:.3f}", sep=" | ")
    print("PASS six splits, primary alarms and pooled metrics")


if __name__ == "__main__":
    main()
