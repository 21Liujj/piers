"""Read-only NumPy checks for the R14 memory chapter. Run without arguments."""
from hashlib import sha256
import json
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def close(a, b, tol=1e-9):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)


def read(path):
    return json.loads((RESULTS / path).read_bytes())


def arrays(path, sha=None, fields=None):
    path = RESULTS / path
    if sha is not None:
        need(sha256(path.read_bytes()).hexdigest() == sha, str(path))
    with np.load(path, allow_pickle=False) as z:
        return {name: z[name] for name in (z.files if fields is None else fields)}


def softmax(a):
    e = np.exp(a - a.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def synthetic():
    rng = np.random.default_rng(1234)
    d = 32
    omega = 10000. ** (-np.arange(0, d, 4) / d)
    for side, keep in ((64, 128), (32, 64)):
        n = side**2
        t = np.arange(n)
        phase = np.column_stack((t % side, t // side))[:, :, None] * omega
        table = np.exp(1j * phase.reshape(n, -1))
        keys = rng.normal(size=(2 * n, d)).view(np.complex128)
        loc = np.sort([rng.choice(n, keep, replace=False) for _ in range(2)])
        src = (loc + n * np.arange(2)[:, None]).ravel()
        idx = loc.ravel()
        q = rng.normal(size=(37, d)).view(np.complex128) * table[:37]
        new = keys[src] * table[idx]
        old = keys[src] * table[:len(idx)]
        close(new, (keys * np.tile(table, (2, 1)))[src])
        # Exact planar rotation error, followed by the dot-product bound.
        e2 = (abs(keys[src])**2 * abs(table[idx] - table[:len(idx)])**2).sum(1)
        close((abs(new - old)**2).sum(1), e2)
        a, b = [(q.conj() @ k.T).real / np.sqrt(d) for k in (old, new)]
        limit = np.linalg.norm(q, axis=1)[:, None] * np.sqrt(e2 / d)
        need(np.all(abs(b - a) <= limit + 1e-12) and abs(b - a).max() > .1, "phase")
        p, r = softmax(a), softmax(b)
        step, w = r - p, p + r
        tv = abs(step).sum(1) / 2
        need(np.all(tv <= np.tanh(np.ptp(b - a, axis=1) / 4) + 1e-12), "TV")
        v = rng.normal(size=(len(idx), d))
        rad = np.linalg.norm(v - v.mean(0), axis=1).max()
        obs = np.linalg.norm(step @ v, axis=1)
        chi = (step**2 / w).sum(1)
        mu = w @ v / 2
        var = w @ (v**2).sum(1) - 2 * (mu**2).sum(1)
        var0 = w @ ((v - v.mean(0))**2).sum(1)
        close(var0 - var, 2 * ((mu - v.mean(0))**2).sum(1))
        need(np.all(obs <= np.minimum(2 * rad * tv, np.sqrt(chi * var)) + 1e-12), "V")
        # All selected logits agree with the corresponding full-support logits.
        full = softmax((q.conj() @ (keys * np.tile(table, (2, 1))).T).real / np.sqrt(d))
        mass = full[:, src].sum(1, keepdims=True)
        close(r, full[:, src] / mass)
        vf = rng.normal(size=(2 * n, 7))
        tail = np.ones(2 * n, dtype=bool)
        tail[src] = False
        missing = full[:, tail] @ vf[tail] / (1 - mass)
        close(full @ vf - r @ vf[src], (1 - mass) * (missing - r @ vf[src]))
    # The TV inequality is sharp. Even a top-key swap can leave the output fixed.
    for span in (.001, 2., 24.):
        a = np.array([-span / 2, 0.])
        p, r = softmax(a), softmax(-a)
        close(abs(p - r).sum() / 2, np.tanh(span / 4))
        close((r - p) @ np.ones((2, 3)), 0)
        close(softmax(a + 17), p)
    # Dense mean = 1/3. Dropping one zero leaves 1/2, a phase error can cancel it.
    vals = np.array([0., 1., 0.])
    close(softmax(np.array([np.log(2.), 0.])) @ vals[:2], vals.mean())
    need(softmax(np.zeros(2)) @ vals[:2] != vals.mean(), "missing mass")
    # More correct pixels can coexist with lower macro IoU.
    h = np.array([[[98, 2], [0, 1]], [[100, 0], [1, 0]]])
    need(h[1].trace() > h[0].trace() and miou(h[1]) < miou(h[0]), "IoU example")
    # Arbitrarily small perturbations can flip a small-margin winner.
    gap = 1e-8
    z = np.array([gap, 0.])
    need(z.argmax() != (z + [-.51 * gap, .51 * gap]).argmax(), "margin")
    print("PASS synthetic axial phases, TV equality, value bounds and counterexamples")


def miou(h):
    t = np.diagonal(h, axis1=-2, axis2=-1)
    return (100 * t / (h.sum(-2) + h.sum(-1) - t).clip(1)).mean(-1)


def outdoor():
    r9 = read("round9/i2_rope/metrics.json")
    source = ROOT / "third_party/effective_omnisam/sam/sam/modeling"
    for k, name in (("rotary", "position_encoding.py"), ("transformer", "sam/transformer.py")):
        raw = (source / name).read_bytes().replace(b"\r\n", b"\n")
        need(sha256(raw).hexdigest() == r9["audit"]["implementation"][k], name)
    need(r9["hist_order"] == ["dense", "1024", "indexed"], "R9 arm order")
    r10 = read("round10/phase/metrics.json")
    phase = arrays("round10/phase/attention.npz", r10["sha"])["x"].astype(float)
    need(phase.shape == (24, 16, 4, 1, 64, 3)
         and np.all(phase[..., 1] <= np.tanh(phase[..., 0] / 4) + 2e-6), "R10 TV")
    r11 = read("round11/link/metrics.json")
    lock = read("round11/link/frozen.json")
    proto = read("round11/link/protocol.json")
    obs = arrays("round11/link/observations.npz", lock["observations"])
    out = arrays("round11/link/outcomes.npz", r11["outcomes"])
    data = obs["means"]
    need(data.shape == (180, 16, 4, 9) and obs["excess"].max() <= 2e-6
         and lock["query_count"] == 180 * 16 * 4 * 64, "R11 value bounds")
    anchors = [proto["ids"].index(k) for k in read("round10/phase/protocol.json")["ids"]]
    close(data[anchors][..., [0, 1, 8]], phase.mean((3, 4)), 2e-5)
    for part, sl in (("syn", slice(80)), ("dense", slice(80, 180))):
        ref = r9[part]
        z = arrays("round9/i2_rope/" + part + "_paired.npz", ref["paired"])
        need(z["ids"].tolist() == out["ids"][sl].tolist() == proto["ids"][sl], "IDs")
        h = z["hist"].reshape(-1, 3, 13, 13)
        t = h.trace(axis1=-2, axis2=-1)
        m = miou(h.sum(0))
        close(m, [ref["mIoU"][k] for k in r9["hist_order"]])
        close(m[2] - m[1], r11[part]["full_miou_pp"][0])
        x = data[sl].mean((0, 1, 2))
        close(x, [r11[part]["means"][k] for k in proto["fields"]])
        counts = out["counts"][sl].sum((1, 2))
        need(out["fields"].tolist() == ["valid", "old_wrong", "corrected", "broken",
                                         "other_flip"], "count order")
        close(counts[:, 2] - counts[:, 3], t[:, 2] - t[:, 1])
        n, wrong, corrected, broken, other = counts.sum(0)
        close(n, h[:, 1].sum())
        close(n - wrong, t[:, 1].sum())
        close(100 * (corrected + broken + other) / n, r11[part]["aggregate_pct"]["valid_flip"][0])
        close(obs["flips"][sl].sum((1, 2)), z["changed_400x2048"])
        print(f"PASS {part} TV={x[1]:.5f} scaled={x[5]:.5f} "
              f"net_correct={corrected-broken} mIoU_pp={m[2]-m[1]:+.5f}")
    # R12 inherited two R11 paths with both a geometry and a position change.
    stream = arrays("round12/joint/counts.npz", fields=("native", "ids", "routes"))
    meta = read("round11/cyclic/metrics.json")
    cyc = arrays("round11/cyclic/dense_paired.npz", meta["dense"]["paired"])
    order = [cyc["ids"].tolist().index(k) for k in stream["ids"]]
    for k in ("ring10", "index10"):
        ix = stream["routes"].tolist().index(k)
        old = cyc["hist"][order, cyc["arms"].tolist().index(k), 0].reshape(100, 13, 13)
        need(np.array_equal(old, stream["native"][100*ix:100*(ix+1)]), "R12 " + k)
    print("PASS R12 raw DensePASS counts match R11 ring10 and index10")


def measured_cost():
    cost = read("round11/cost/metrics.json")
    for j, arm in enumerate(cost["order"]):
        rows = read(f"round11/cost/block{j}.json")["records"]
        need(len(rows) == cost["n"] == 12, "A800 cohort")
        keep = 4096 if arm == "dense" else 128
        seq = [keep * t for t in range(1, 9)] * 2
        if arm in ("flat", "fresh"):
            seq = [576] * 16
        for row in rows:
            need(row["arm"] == arm and row["changed_pixels"] == 0, "A800 map")
            close([row["tokens"], row["peak_tokens"]], [sum(seq), max(seq)])
            close([row["memory_mib"], row["position_mib"], row["peak_memory_mib"]],
                  np.array([sum(seq), sum(seq), max(seq)]) * 64 * 4 / 2**20)
    for arm, summary in cost["arms"].items():
        rows = [r for j, k in enumerate(cost["order"]) if arm == k
                for r in read(f"round11/cost/block{j}.json")["records"]]
        for field in ("wall_ms", "attention_ms", "selection_ms", "peak_alloc_mib"):
            close(np.mean([r[field] for r in rows]), summary[field]["mean"])
    print("PASS R11 logical feature bytes and A800 block means")


def fold(x, params, method):
    if method == "raw":
        return np.eye(8), np.zeros(8)
    w = np.asarray(params["affine" if method == "macro" else "balanced"])
    b = np.asarray(params["macro"]) if method == "macro" else np.zeros(8)
    beta = params["beta"]
    design = np.column_stack([np.ones(len(x)), (x - x.mean(1, keepdims=True)) / 4])
    m = beta * np.eye(8) + (w[1:] - w[1:].mean(0)) / 4
    close(beta * x + design @ w + b, x @ m + (w[0] + b), 2e-12)
    close(m.sum(0), beta, 2e-12)
    return m, w[0] + b


def margins(x, y, head0, head1):
    # x and y are paired log-posteriors. Neither argument contains true labels.
    m, b = head0
    u, c = head1
    base = x @ m + b
    winner = base.argmax(1)
    gap = np.take_along_axis(base, winner[:, None], axis=1) - base
    # Transport old head to y, then switch parameters. Centered input change
    # leaves all pairwise margins unchanged because all column sums are equal.
    size = abs(m[:, :, None] - m[:, None, :]).sum(0)
    head_shift = y @ (u - m) + (c - b)
    head = abs(head_shift - np.take_along_axis(head_shift, winner[:, None], axis=1))
    budget = np.ptp(y - x, axis=1)[:, None] * size[winner] / 2 + head
    ordinary = abs(y - x).max(1, keepdims=True) * size[winner] + head
    new = y @ u + c
    actual = np.take_along_axis(new, winner[:, None], axis=1) - new
    need(np.all(abs(actual - gap) <= budget + 2e-12), "Pairwise score bound")
    def certified(bound):
        return np.all((gap > bound + 2e-12) | (np.arange(8) == winner[:, None]), axis=1)
    cert, naive = certified(budget), certified(ordinary)
    flip = new.argmax(1) != winner
    need(np.all(~naive | cert), "Centering relaxed a certificate")
    need(not np.any(flip & cert), "Certified winner changed")
    return int(naive.sum()), int(cert.sum()), int(flip.sum())


def indoor():
    refit = read("round13/refit/metrics.json")
    fixed = read("round13/factor/metrics.json")
    z = arrays("round13/refit/paired.npz", refit["paired"])
    f = arrays("round13/factor/paired.npz", fixed["paired"])
    for k in ("ids", "groups", "arms", "methods", "regions", "gt_sha"):
        need(np.array_equal(z[k], f[k]), k)
    need(z["arms"].tolist() == ["c2", "c4", "c2_index", "c4_index"]
         and z["methods"].tolist() == ["raw", "macro", "balanced"]
         and len(set(z["groups"])) == 68 and len(z["ids"]) == 373, "Indoor cohort")
    a, b = z["hist"], f["hist"]
    need(np.array_equal(a[:, :, 0], b[:, :, 0]) and np.array_equal(a[:, 3], b[:, 3]),
         "R13 frozen controls")
    for i, region in enumerate(z["regions"]):
        for j, method in enumerate(z["methods"]):
            v = refit[region][method]
            r, s = [miou(h[:, :, j, i].sum(0)) for h in (a, b)]
            close(r[3] - r[1], v["delta_pp"]["c4_index-c4"][0])
            close(s[3] - s[1], v["fixed_delta_pp"]["c4_index-c4"][0])
            close(-(r[1] - s[1]), v["effect_shift_pp"]["c4_index-c4"][0])
            close((r[2] - r[0] + r[3] - r[1]) / 2, v["delta_pp"]["position"][0])
    fast = read("round13/fast/metrics.json")
    audit = read("round13/fast/audit.json")
    need({d["key"] for d in audit} == set(z["ids"]) and len(audit) == 373, "Fast audit")
    for method, stats in fast["methods"].items():
        close(sum(r[method]["resolved"] for r in audit), stats["resolved"])
        close([sum(r[method]["changed"] for r in audit), stats["changed"]], [0, 0])
    print("PASS R13 paired head contrasts and archived fast decision audit")

    # Post hoc in-sample diagnostic. No fitting or rule selection here.
    p = read("round13/refit/protocol.json")
    params = read("round13/refit/model.json")
    old = arrays("round13/transfer/samples.npz", p["calibration"])
    new = arrays("round13/refit/samples.npz", params["samples"])
    need(read("round13/transfer/protocol.json")["arms"] == ["legacy18", "c4_index"]
         and p["arms"] == z["arms"].tolist() and np.array_equal(old["ids"], new["ids"])
         and len(set(old["ids"])) == 104 and not set(old["ids"]).intersection(z["ids"]),
         "Sample pairing")
    valid = old["y"] < 8
    need(valid.sum() == 87080, "Valid calibration sites")
    x, y = [-s["x"][:, 1][valid].astype(float) / 2048 for s in (new, old)]
    for method in ("raw", "macro", "balanced"):
        c4 = fold(x, params["params"]["c4"], method)
        indexed = fold(y, params["params"]["c4_index"], method)
        for name, start in (("shared", indexed), ("refit", c4)):
            if method == "raw" and name == "refit":
                continue
            ordinary, certified, flips = margins(x, y, start, indexed)
            print(f"PASS R13 sample {method}/{name} n={len(x)} ordinary={ordinary} "
                  f"stable_cert={certified} "
                  f"changed={flips} changed_in_cert=0")


if __name__ == "__main__":
    synthetic()
    outdoor()
    measured_cost()
    indoor()
