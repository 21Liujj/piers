"""Run python -B scripts/paper/round14_i3_check.py. Read-only CPU checks for the I3 chapter.

No network, framework, RGBs, external weights or labels required. The R11
bound and its extension to at most K observations use exact rational arithmetic.
"""
from fractions import Fraction
from itertools import permutations, product
import json
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "results"


def read(name):
    return json.loads((ROOT / (name + ".json")).read_bytes())


def arrays(name):
    with np.load(ROOT / (name + ".npz"), allow_pickle=False) as z:
        return dict(z)


def check(ok, where):
    if not ok:
        raise ValueError(where)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)


def interval(x):
    return np.r_[x[0], np.quantile(x[1:], [.025, .975])]


def counts(h):
    t = h.diagonal(axis1=-2, axis2=-1)
    return t, h.sum(-1) + h.sum(-2) - t


def score(h):
    t, u = counts(h)
    return (t / u.clip(1)).mean(-1) * 100


def period(groups, width, shift):
    """The histories form a multiset of ordered tuples."""
    moved = sorted(tuple((a+shift) % width for a in seq) for seq in groups)
    return moved == sorted(map(tuple, groups))


def geometry():
    plans = read("round10/ring/protocol")["geometry"]
    for arm, spec in plans.items():
        s = np.array(spec["starts"])
        x = np.arange(2048)
        local = (x - s[:, None]) % 2048
        visits = (local < 512).sum(0)
        rho = abs((local - 256 + 1024) % 2048 - 1024).min(0).max()
        gaps = np.diff(np.r_[np.sort(s), s.min()+2048])
        check(rho == gaps.max() // 2 == spec["radius"], arm + " radius")
        check((visits.min(), visits.max(), visits.sum()) ==
              (spec["min_views"], spec["max_views"], spec["total"]), arm + " visits")
        if arm != "line":
            n = len(np.unique(s))
            check(rho == ((2048+n-1)//n)//2, arm + " minimax")
        print("R10", arm, "radius, min/max visits", rho, visits.min(), visits.max())
    histories = read("round11/orbit/protocol")["layouts"]
    for arm, starts in histories.items():
        seq = [starts[:9], starts[9:]]
        check(sorted(starts) == sorted(plans["ring"]["starts"]), "R11 centers")
        check(period(seq, 2048, 1024) == (arm == "orbit"), "R11 order")
        check(not period(seq, 2048, 512), "R11 quarter")
    return read("round13/factor/protocol")["layouts"]


def depth_theorem(layouts):
    w, length = 1024, 512
    x = np.arange(w)
    offsets = (0, 85, 171)
    start = np.arange(4)[:, None]*256 + offsets
    check(start.tolist() == layouts["c4"], "R13 starts")
    u = (x-start[:, :, None]) % w
    weights = np.where(u < length, np.sin(np.pi*(u+.5)/length)**2, 0)
    close(weights.sum((0, 1)), 3)
    close((u < length).sum((0, 1)), np.full(w, 6))
    orders = list(permutations(range(3)))
    maps = weights[:, np.array(orders)]
    uniform, closed = [], []
    risk = []
    for order in product(range(6), repeat=4):
        mass = maps[np.arange(4), order].sum(0)/3
        residual = mass-1/3
        risk.append(np.mean(np.sum(residual**2, axis=0)))
        if abs(residual).max() < 1e-12:
            uniform.append(order)
        history = [start[g, list(orders[j])] for g, j in enumerate(order)]
        if period(history, w, 256):
            closed.append(order)
    check(uniform == closed == [(i,)*4 for i in range(6)], "Depth equivalence")
    print("R14 schedules / uniform / next residual energy", len(risk), len(uniform),
          f"{sorted(risk)[6]:.10f}")
    for arm in ("c2", "c4"):
        seq = layouts[arm]
        check(seq == layouts[arm+"_index"], "R13 index order")
        check(period(seq, w, 512) and period(seq, w, 256) == (arm == "c4"), "R13 orbit")
        mass = sum(weights[g, np.array([offsets.index(a % 256) for a in seq[g]])]
                   for g in range(4))/3
        z = mass[2]-mass[0]
        formula = (np.cos(2*np.pi*(x+.5)/length) -
                   np.cos(2*np.pi*(x+.5-171)/length))/3
        close(z, formula if arm == "c2" else np.zeros(w))
        energy = ((mass-1/3)**2).sum(0).mean()
        close(energy, np.sin(np.pi*171/length)**2/9 if arm == "c2" else 0.)
        # A recurrent toy classifier outputs (.25,.50,.75) at depths 0,1,2.
        # Its constant input equals every roll. A nonconstant decision falsifies C4.
        output = (.25*z > 1e-12)
        flips = [int(np.count_nonzero(output != np.roll(output, d))) for d in (256, 512)]
        # Four columns are exactly tied and remain in the background.
        check(flips == ([1020, 0] if arm == "c2" else [0, 0]), "Toy recurrence")
        seam = np.minimum(x, w-1-x) < 64
        print("R14", arm, "energy, mean depth seam/interior, synthetic 90/180 flips",
              f"{energy:.9f} {1+z[seam].mean():.6f} {1+z[~seam].mean():.6f}", flips)


def support(a, k, optional):
    """Max sum of K per-image scores. The optional variant permits zero gain by skipping."""
    best = a.max(1)
    if optional:
        best = np.maximum(best, 0)
    return np.sort(best, axis=0)[-k:].sum(0)


def certificate(h, k, optional):
    """Exact secant replay. h[:,0] is the base, h[:,1:] are candidate actions."""
    t, u = counts(h.astype(object))
    dt, du = t[:, 1:] - t[:, :1], u[:, 1:] - u[:, :1]
    t, u = t[:, 0].sum(0), u[:, 0].sum(0)
    x = u*dt-t*du
    def opt(a):
        return support(a, k, optional)
    lo, hi = u-opt(-du), u+opt(du)
    check(lo.min() > 0, "Unbounded class ratio")
    left, right = np.minimum(-opt(-x), 0), np.maximum(opt(x), 0)
    f1 = np.array([Fraction(x1, b*h1) for x1,b,h1 in zip(left,u,hi)], dtype=object)
    f2 = np.array([Fraction(x2, b*l1) for x2,b,l1 in zip(right,u,lo)], dtype=object)
    slope = np.divide(f2-f1, right-left, out=np.full_like(u, Fraction(0)), where=right > left)
    gain = (x*slope).sum(-1)
    bound = (opt(gain) + (f1-slope*left).sum()) * 100 / len(u)
    i = np.argsort(-gain.max(1), kind="stable")[:k]
    if optional:
        i = i[gain.max(1)[i] > 0]
    j = gain.argmax(1)[i]
    change = [Fraction(a+d, b+e) - Fraction(a, b)
              for a,b,d,e in zip(t,u,dt[i,j].sum(0),du[i,j].sum(0))]
    achieved = sum(change) * 100 / len(u)
    check(achieved <= bound and len(i) <= k, "Feasible plan")
    return achieved, bound, len(i)


def verify_certificates():
    rng = np.random.default_rng(1234)
    # Enumerate all skip / action 1 / action 2 choices on four images.
    for _ in range(8):
        h = rng.integers(1, 30, (4, 3, 3, 3))
        for k, optional in product((1, 2, 4), (False, True)):
            values = [score(h[np.arange(4), a].sum(0)) for a in product(range(3), repeat=4)
                      if np.count_nonzero(a) == k or (optional and np.count_nonzero(a) < k)]
            truth = max(values) - score(h[:, 0].sum(0))
            low, high, _ = certificate(h, k, optional)
            check(low-1e-10 <= truth <= high+1e-10, "Exhaustive small oracle")
    print("R14 small enumerated certificate checks", 48)


def historical():
    r9 = arrays("round9/fusion/syn_paired")
    v = score(r9["h"][:, :, 1].sum(0).reshape(-1, 13, 13))
    s = read("round9/fusion/metrics")["syn"]["seam128"]
    close(v, [s["mIoU"][k] for k in r9["arms"]])
    print("R9 seam learned-cosine pp", s["delta"]["learned-cosine"])
    caps = read("round11/active_joint/bounds")
    reports = read("round11/active_joint/metrics")
    for part, n in (("syn", 80), ("replica", 86), ("dense", 100)):
        stem = "round10/replica/" if part == "replica" else "round10/ring/"
        path = "paired" if part == "replica" else part+"_paired"
        old = arrays(stem+path)
        ref = read(stem+"metrics")[part]
        labels = old["arms"].tolist()
        m = score(old["hist"].sum(0).reshape(6, 5, 13, 13))
        for r, region in enumerate(old["regions"]):
            close(m[:, r], [ref[region]["mIoU"][a] for a in labels])
        print("R10", part, "ring-line full/seam/core, ring-paired seam",
              np.round(m[5, :3]-m[1, :3], 6), round(m[5, 1]-m[3, 1], 6))
        if part != "replica":
            z = arrays("round11/orbit/"+part+"_paired")
            check(z["stability"].tolist() == ["line_180", "ring_180", "orbit_180",
                                               "ring_90", "orbit_90"], "Orbit labels")
            check(z["changes"].shape == (n, 5) and not z["changes"][:, 2].any(), "Half turn")
            print("R11", part, "flip %", np.round(100*z["changes"].mean(0)/(2048*400), 5))
        data = arrays("round11/active/"+part+"_paired")
        check(data["arms"][1:7].tolist() == ["base"]+caps["proposals"], "Action ids")
        check(np.array_equal(old["ids"], data["ids"]) and
              np.array_equal(old["hist"][:, 5], data["hist"][:, 1]), "Historical baseline")
        h = data["hist"][:, 1:7, 0].reshape(n, 6, 13, 13)
        base = score(h[:, 0].sum(0))
        for pct in ("25", "100"):
            b = caps[part][pct]
            k = n*int(pct)//100
            check(k == b["k"] == len(b["oracle_actions"]), "Oracle budget")
            actions = [0 if name not in b["oracle_actions"] else
                       1+caps["proposals"].index(b["oracle_actions"][name]) for name in data["ids"]]
            check(np.count_nonzero(actions) == k, "Oracle ids")
            close(score(h[np.arange(n), actions].sum(0))-base, b["feasible_pp"])
            _, hi, _ = certificate(h, k, False)
            close(float(hi), b["secant_upper_pp"])
            low, relaxed, used = certificate(h, k, True)
            check(b["feasible_pp"] <= relaxed+1e-10, "Relaxed bound below known feasible plan")
            if k == n:
                check(low > hi, "Strict oracle gap for allowing abstention")
            print(f"R11 {part} K={k} fixed=[{b['feasible_pp']:.8f},{float(hi):.8f}] "
                  f"optional=[{float(low):.8f},{float(relaxed):.8f}] used={used}")
            if part != "replica":
                plans = arrays("round11/active_joint/"+part+"_plan")
                check(np.array_equal(plans["ids"], data["ids"]), "Plan order")
                block = reports[part][pct]["regions"]["full"]
                for rule, rank, picks in zip(plans["rules"], plans["rank"], plans["choices"]):
                    keep = np.zeros(n, int)
                    keep[rank[:k]] = 1+picks[rank[:k]]
                    close(score(h[np.arange(n), keep].sum(0)), block["mIoU"][rule])
                print("R11 joint-entropy pp", block["delta_pp"]["joint-entropy"])


def indoor():
    old = arrays("round13/indoor/paired")
    flips = old["flipped"][:, :, :, 0].sum(0)
    check(old["shifts"].tolist() == [256, 512] and old["flipped"].shape[0] == 12,
          "Indoor rotations")
    check(old["arms"].tolist()[1:4] == ["c2", "c4", "c4_index"] and
          flips[1:4].tolist() == [[456791, 0], [0, 0], [0, 0]], "Measured rotations")
    print("R13 12-image 90/180 raw flips", flips.tolist())
    z = arrays("round13/factor/paired")
    ref = read("round13/factor/metrics")
    check(z["arms"].tolist() == ["c2", "c4", "c2_index", "c4_index"] and
          z["methods"][0] == "raw" and z["regions"].tolist() == ["full", "seam64", "interior"],
          "Factorial labels")
    h = z["hist"][:, :, 0]
    check(np.array_equal(h[:, :, 0], h[:, :, 1]+h[:, :, 2]), "Region split")
    check(np.all(h.sum(-1) == h[:, :1].sum(-1)), "True class marginals")
    rooms, ix = np.unique(z["groups"], return_inverse=True)
    check((len(ix), len(rooms)) == (373, 68), "Room grouping")
    t, u = counts(h)
    stats = np.stack((t, u), axis=-1)
    table = np.zeros((68, 4, 3, 8, 2))
    np.add.at(table, ix, stats)
    rng = np.random.default_rng(1234)
    draws = np.vstack([np.ones(68), rng.multinomial(68, np.full(68, 1/68), 10000)])
    pooled = (draws @ table.reshape(68, -1)).reshape(-1, 4, 3, 8, 2)
    iou = pooled[..., 0]/pooled[..., 1].clip(1)
    lam = pooled[:, :, 1, :, 1]/pooled[:, :, 0, :, 1].clip(1)
    for r, region in enumerate(z["regions"]):
        close(100*iou[0, :, r].mean(-1), [ref[region]["raw"]["mIoU"][a] for a in z["arms"]])
    for b, a in ((1, 0), (3, 2), (3, 1)):
        title = z["arms"][b]+"-"+z["arms"][a]
        diff = iou[:, b]-iou[:, a]
        avg = (iou[:, b]+iou[:, a])/2
        midpoint = (lam[:, b]+lam[:, a])/2
        terms = [midpoint*diff[:, 1], (1-midpoint)*diff[:, 2],
                 (lam[:, b]-lam[:, a])*(avg[:, 1]-avg[:, 2])]
        close(sum(terms), diff[:, 0])
        for r, region in enumerate(z["regions"]):
            close(interval(100*diff[:, r].mean(-1)), ref[region]["raw"]["delta_pp"][title])
        print("R14", title, "full, seam, interior, union shift pp with room bootstrap")
        for term in [diff[:, 0]]+terms:
            print("  ", np.round(interval(100*term.mean(-1)), 6))


def transfer_and_cost():
    z = arrays("round13/wild/paired")
    h = z["hist"][:, :, 0].sum(0)
    c = z["channels"]
    t = h[:, np.arange(len(c)), c]
    u = h.sum(-1)+h.sum(-2)[:, c]-t
    m = (100*t/u.clip(1)).mean(-1)
    ref = read("round13/wild/metrics")["full"]
    close(m, [ref["mIoU"][a] for a in z["arms"]])
    check(h[0].sum() == ref["valid_pixels"] == 89234637, "WildPASS support")
    print("R13 WildPASS mapped four classes", dict(zip(z["arms"].tolist(), m.round(6).tolist())))
    layout = read("round13/indoor/protocol")["layouts"]
    blocks = [read("round13/timing/block"+str(j)) for j in range(10)]
    for arm, obj in read("round13/timing/metrics")["arms"].items():
        rows = [r for block in blocks if block["arm"] == arm for r in block["records"] if not r["warm"]]
        trace = [64*i for group in layout[arm] for i in range(1, len(group))]
        check(len(rows) == 24 and all(r["tokens"] == trace for r in rows), "Timing trace")
        check(sum(trace) == obj["tokens"] and max(trace) == obj["peak_tokens"], "Timing budget")
        ms = np.percentile([r["wall_ms"] for r in rows], [50, 95])
        close(ms, [obj["p50_ms"], obj["p95_ms"]])
        print("R13", arm, "tokens, P50/P95 ms", sum(trace), ms.round(3))


if __name__ == "__main__":
    depth_theorem(geometry())
    verify_certificates()
    historical()
    indoor()
    transfer_and_cost()
    print("PASS round14 I3")
