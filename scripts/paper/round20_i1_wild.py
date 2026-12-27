"""Frozen R19 I1 policies on new WildPASS d18 predictions. CPU replay."""
import argparse
from pathlib import Path
import numpy as np

from round9_verify import valid_hash
from round11_active import ROOT, digest, read, require as check
from round13_i1 import same, write
from round13_wild import manifest
from round13_wild_score import validate
from round16_visual import CHECKPOINT
from round18_clip_extract import NAMES, PROMPTS
from round18_i1_clip import margin
from round19_i1_domain import (ARMS, C, DRAWS, SEED, WEIGHTS, VISUAL, OUT as SOURCE,
                               inputs, fit_source)

OUT = ROOT/"results/round20/i1_wild"
D18 = OUT.parent/"d18"
HISTORY = ROOT/"results/round13/wild"
DESIGN = "82af8ec9939433d211042bced387dda4def80589b4b2f5d912e7656b82406094"
CLASSES = ("road", "sidewalk")
PAIRS = [("removal", a) for a in ARMS if a != "removal"] + [("geometry", "all")]


def script(name):
    return digest(Path(__file__).with_name(name+".py"))


def decisions(area, x, margins, fit):
    """Apply the stored R19 scaling and coefficients. Never fit on target rows."""
    full, erased, only = margins.transpose(2, 0, 1)
    gates = [np.ones_like(area, bool)]
    for arm, extra in zip(ARMS[1:], (None, None, full-erased, full, only)):
        if arm == "area":
            score = area
        else:
            z = x if extra is None else np.dstack((x, extra))
            d = z.shape[2]
            mean, std, b, c = np.split(np.asarray(fit["coefficients"][arm]), [d, 2*d, 3*d+1])
            a = np.concatenate([np.ones((*z.shape[:2], 1)), (z-mean)/std], axis=2)
            score = (a@b - np.logaddexp(0., -(a@c))).round(7)
        gates.append((area >= 16) & (score > fit["cuts"][arm][0]))
    result = np.stack(gates)
    result.setflags(write=False)
    return result


def source_fit():
    prior = read(SOURCE/"metrics.json")
    rows, _, names, area, x, margins = inputs()
    check(prior["code"] == script("round19_i1_domain") and prior["arms"] == ARMS
          and names == prior["classes"] == list(NAMES) and names[:2] == list(CLASSES)
          and prior["features"] == digest(SOURCE/"paired.npz")
          and prior["counts"] == digest(VISUAL/"paired.npz")
          and prior["design"] == digest(SOURCE/"design.json") and prior["weights"] == WEIGHTS
          and all(script(k) == v for k, v in prior["sources"].items()), "R19 provenance")
    old, fit, _ = fit_source([r["key"] for r in rows], area, x, margins)
    frozen = prior["fit"]
    same(fit, frozen)
    check(np.array_equal(old, decisions(area, x, margins, frozen)), "R19 gates")
    return frozen


def features(z, rows):
    protocol = read(D18/"protocol.json")
    lock, views = read(D18/"frozen.json"), read(OUT/"frozen.json")
    ids = [r["key"] for r in rows]
    check(protocol["rows"] == [{k:r[k] for k in ("key", "id", "rgb", "pixels")} for r in rows]
          and protocol["checkpoint"] == z["checkpoint"].item() == CHECKPOINT
          and protocol["code"] == script("round20_wild_predict")
          and protocol["d18"] == script("round16_visual") and protocol["text"] is False
          and lock["protocol"] == digest(D18/"protocol.json")
          and set(lock["records"]) == set(ids) and all(map(valid_hash, lock["records"].values()))
          and z["pred_sha"].tolist() == [lock["records"][k] for k in ids], "Frozen d18")
    check(views["predictions"] == digest(D18/"frozen.json")
          and valid_hash(views["views"]) and views["views"] == z["views"].item()
          and z["ids"].tolist() == ids and z["rgb"].tolist() == [r["rgb"] for r in rows]
          and z["pixels"].tolist() == [r["pixels"] for r in rows]
          and z["weights"].item() == WEIGHTS and z["code"].item() == script("round20_wild_extract")
          and z["clip"].item() == script("round18_clip_extract")
          and z["prompts"].tolist() == [p.format(c) for c in NAMES for p in PROMPTS],
          "Frozen RGB views, weights or prompts")
    area, n, start, x, sim = (z[k] for k in ("area", "n", "start", "geom", "sim"))
    check(area.shape == n.shape == start.shape == (400, C) and area.dtype == n.dtype == np.int64
          and area.min() >= 0 and area.sum(1).max() <= 400*2048
          and start.dtype.kind == "i" and start.min() >= 0 and start.max() < 2048
          and np.all((n*2048 >= area*400) & (n <= np.minimum(area, 400**2)))
          and x.shape == (400, C, 17) and x.dtype == np.float64 and np.isfinite(x).all()
          and np.array_equal(x[:, :, 6:], np.broadcast_to(np.eye(C), (400, C, C)))
          and np.allclose(x[:, :, 0], np.log1p(area))
          and sim.shape == (400, C, 3, C) and sim.dtype == np.float32
          and np.max(abs(sim)) <= 1.0001, "Crop, geometry or CLIP range")
    return area, x, margin(sim, n)


def counts(z, rows, area):
    h = z["hist"]
    check(z["gt_sha"].tolist() == [r["gt"] for r in rows] and h.shape == (400, 4, 13)
          and h.dtype == np.int64 and h.min() >= 0 and np.all(h.sum(1)[:, :C] <= area),
          "Target histograms, support or GT identity")
    # Only the row masses of historical predictions are used, never their decisions.
    check(digest(HISTORY/"paired.npz") == read(HISTORY/"metrics.json")["paired"], "R13 ledger")
    with np.load(HISTORY/"paired.npz", allow_pickle=False) as old:
        validate(dict(old), rows)
        check(np.array_equal(h.sum(2), old["hist"][:, 0, 0].sum(2)), "R13 GT support")
    return h


def ratio(num, den):
    return np.divide(100*num, den, out=np.full(den.shape, np.nan), where=den > 0)


def interval(v):
    valid = v[1:][np.isfinite(v[1:])]
    point = float(v[0]) if np.isfinite(v[0]) else None
    lo, hi = np.quantile(valid, [.025, .975]).tolist() if len(valid) else (None, None)
    return [point, lo, hi]


def stats(h, gates, w):
    truth = h.sum(2)[:, :2]
    pred = h.sum(1)[:, :2]
    tp = h[:, (0, 1), (0, 1)]
    pos = truth > 0
    gt, positive, negative = w@truth, w@pos, w@(~pos)
    support = {}
    for name, idx in (("road", [0]), ("sidewalk", [1]), ("pooled", [0, 1])):
        p, n = positive[:, idx].sum(1), negative[:, idx].sum(1)
        support[name] = dict(positive=int(p[0]), negative=int(n[0]),
                             no_positive_draws=int((p[1:] == 0).sum()),
                             no_negative_draws=int((n[1:] == 0).sum()))
    series, events, empty = {}, {}, {}
    for arm, active in zip(ARMS, gates[:, :, :2]):
        alive = active & (pred > 0)
        alarm = (~pos) & active & (pred >= 16)
        hit, false = w@(tp*active), w@((pred-tp)*active)
        iou = ratio(hit, gt+false)
        recall = w@((tp*active)/truth.clip(1))
        a = w@alarm
        events[arm] = (alive, alarm)
        values = dict(macro_iou=iou.mean(1), alarms=a.sum(1),
                      negative_fpr=ratio(a.sum(1), negative.sum(1)),
                      positive_recall=ratio(recall.sum(1), positive.sum(1)),
                      retained=w@alive.sum(1), tp=hit.sum(1), fp=false.sum(1))
        for j, name in enumerate(CLASSES):
            fields = dict(iou=iou[:, j], alarms=a[:, j], tp=hit[:, j], fp=false[:, j],
                          retained=w@alive[:, j], negative_fpr=ratio(a[:, j], negative[:, j]),
                          positive_recall=ratio(recall[:, j], positive[:, j]))
            values.update({name+"_"+k:v for k, v in fields.items()})
        series[arm] = values
        empty[arm] = dict(macro=int(np.isnan(iou[1:]).any(1).sum()),
                          by_class=np.isnan(iou[1:]).sum(0).tolist())
    arms = {k:{name:interval(v) for name, v in vals.items()} for k, vals in series.items()}
    delta, changes = {}, {}
    for a, b in PAIRS:
        key = a+"-"+b
        va, vb = series[a], series[b]
        diff = {name:va[name]-vb[name] for name in va}
        # Exact finite change in IoU. Each term uses the new union as denominator.
        for j, cls in enumerate(CLASSES):
            prefix = cls+"_"
            union = gt[:, j]+va[prefix+"fp"]
            gains = ratio(diff[prefix+"tp"], union)
            losses = -ratio(diff[prefix+"fp"]*vb[prefix+"iou"]/100, union)
            ok = np.isfinite(diff[prefix+"iou"])
            np.testing.assert_allclose((gains+losses)[ok], diff[prefix+"iou"][ok], atol=1e-10)
            diff[prefix+"tp_effect"] = np.where(ok, gains, np.nan)
            diff[prefix+"fp_effect"] = np.where(ok, losses, np.nan)
        delta[key] = {name:interval(v) for name, v in diff.items()}
        change = {}
        for tag, u, v in zip(("masks", "alarms"), events[a], events[b]):
            change[tag+"_added"] = (u & ~v).sum(0).tolist()
            change[tag+"_removed"] = (~u & v).sum(0).tolist()
        # Split FP changes by support. An alarm only observes part of the second term.
        u, v = events[a][0], events[b][0]
        for tag, altered in (("added", u & ~v), ("removed", ~u & v)):
            change[tag] = dict(positives=(altered & pos).sum(0).tolist(),
                               tp=(tp*altered).sum(0).tolist(),
                               fp_positive=((pred-tp)*altered*pos).sum(0).tolist(),
                               fp_negative=(pred*altered*~pos).sum(0).tolist())
        changes[key] = change
    return dict(valid=int(h.sum()), truth=h.sum((0, 2)).tolist(), support=support,
                zero_union_draws=empty, arms=arms, delta=delta, changes=changes)


def compare(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(compare(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(compare(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return isinstance(b, (float, int)) and abs(a-b) < 1.e-8
    return a == b


def run(verify):
    design = read(OUT/"design.json")
    check(digest(OUT/"design.json") == DESIGN and design["arms"] == ARMS
          and SEED == 1234 and DRAWS == 10000, "Design changed")
    fit = source_fit()
    rows = manifest()
    with np.load(OUT/"paired.npz", allow_pickle=False) as z:
        area, x, margins = features(z, rows)
        gates = decisions(area, x, margins, fit)
        packed = np.packbits(gates).tobytes().hex()
        h = counts(z, rows, area)
    w = np.vstack([np.ones(400), np.random.default_rng(SEED).multinomial(
        400, np.full(400, 1/400), DRAWS)])
    report = stats(h, gates, w)
    report.update(design=DESIGN, code=digest(Path(__file__)), paired=digest(OUT/"paired.npz"),
        frozen=digest(OUT/"frozen.json"), d18=digest(D18/"frozen.json"),
        source=digest(SOURCE/"metrics.json"), prior_support=digest(HISTORY/"paired.npz"),
        sources={k:script(k) for k in ("round13_wild", "round13_wild_score", "round18_i1_clip",
                                      "round19_i1_domain", "round20_wild_extract", "round20_wild_predict")},
        seed=SEED, draws=DRAWS, primary=design["primary"], images=len(rows),
        classes=list(CLASSES), gate_order=ARMS, gates_shape=list(gates.shape), gates_hex=packed,
        format="Point, lower and upper 95% paired percentiles. IoU and rates in percent; differences "
               "in percentage points. Masks counted on valid pixels only. Query order road, sidewalk.")
    for key in ("removal-geometry", "removal-all", "geometry-all"):
        row = report["delta"][key]
        print(key, {k:row[k] for k in ("macro_iou", "alarms", "positive_recall")})
    if verify:
        check(compare(report, read(OUT/"metrics.json")), "Changed results")
        print("PASS R19 source, d18, WildPASS support, frozen gates, paired intervals and IoU effects")
    else:
        write(OUT/"metrics.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score", "verify"))
    run(parser.parse_args().stage == "verify")
