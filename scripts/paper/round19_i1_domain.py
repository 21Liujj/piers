"""I1 on d18 masks, from real to synthetic panoramas. CPU replay.

geometry(y) is feature extraction only. Neither importing this module nor calling
geometry reads labels, old text masks, predictions or any file on disk.
"""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"results/round19/i1_domain"
VISUAL = ROOT/"results/round16/visual"
C = 11
ARMS = ["all", "area", "geometry", "removal", "full", "only"]
SEED, DRAWS = 1234, 10000
WEIGHTS = "9ecdaef325b20e7283dc6a32f92aa638d100899e4f084c2462d3832eeea0b26e"


def geometry(y):
    """R10 semantic-only mask geometry, for every query including empty masks."""
    if y.shape != (400, 2048) or y.dtype != np.uint8 or y.max() >= 13:
        raise ValueError("Expected a uint8 d18 class map, 400 rows by 2048 columns")
    classes = np.arange(C, dtype=np.uint8)
    masks = y[None] == classes[:, None, None]
    rows = masks.sum(2, dtype=np.int64)
    area = rows.sum(1)
    den = area.clip(1)
    tiles = masks.reshape(C, 8, 50, 32, 64).sum((2, 4)).reshape(C, -1)
    latitude = (np.arange(400)+.5)/400
    center = rows @ latitude / den
    spread = np.sqrt((rows @ (latitude**2) / den-center**2).clip(0))
    return np.column_stack([np.log1p(area), np.log1p((rows > 0).sum(1)), center, spread,
                            tiles.max(1)/den, np.log1p((tiles > 0).sum(1)), np.eye(C)])


def stamp(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def inputs():
    from round13_i1 import check, read
    from round18_i1_clip import margin
    protocol = read(VISUAL/"protocol.json")
    lock = read(VISUAL/"frozen.json")
    rows = protocol["rows"]
    ids = [r["key"] for r in rows]
    parts = np.array([r["part"] for r in rows])
    check(lock["protocol"] == stamp(VISUAL/"protocol.json") and protocol["arms"][0] == "d18"
          and not protocol["text"] and not protocol["calibration"]
          and len(ids) == len(set(ids)) == len({r["group"] for r in rows}) == 266
          and parts.tolist() == ["syn"]*80 + ["dense"]*100 + ["replica"]*86
          and ids == [r["key"] for r in lock["records"]], "R16 order or arm")
    cfg = read(ROOT/"configs/piers/paper20261109/tasks.json")
    classes = cfg["densepass13"]["classes"]
    check(classes == cfg["synpass13"]["classes"] and len(classes) == 13, "Label mapping")
    templates = ["a photo of a {}.", "a street scene with {}.", "a close-up photo of {}."]
    with np.load(OUT/"paired.npz", allow_pickle=False) as z:
        check(z["ids"].tolist() == ids and z["rgb"].tolist() == [r["rgb"] for r in rows]
              and z["pred_sha"].tolist() == [r["sha"][0] for r in lock["records"]]
              and z["code"].item() == stamp(Path(__file__).with_name("round18_clip_extract.py"))
              and z["weights"].item() == WEIGHTS
              and z["prompts"].tolist() == [p.format(c) for c in classes[:C] for p in templates],
              "Wrong images, predictions, prompts, extractor or weights")
        n, area, start, x, sim = (z[k] for k in ("n", "area", "start", "geom", "sim"))
    check(area.shape == n.shape == start.shape == (266, C) and area.dtype == n.dtype == np.int64
          and area.min() >= 0 and area.sum(1).max() <= 400*2048 and start.min() >= 0
          and start.max() < 2048 and np.all((n*2048 >= area*400) & (n <= np.minimum(area, 400**2)))
          and x.shape == (266, C, 17) and x.dtype == np.float64 and np.isfinite(x).all()
          and np.all(x[:, :, 6:] == np.eye(C)) and np.allclose(x[:, :, 0], np.log1p(area))
          and sim.shape == (266, C, 3, C) and sim.dtype == np.float32 and np.max(abs(sim)) <= 1.0001,
          "Crop, area, geometry or CLIP ranges")
    return rows, parts, classes[:C], area, x, margin(sim, n)


def fit_source(ids, area, x, margins):
    """Decode only the contiguous DensePASS confusion rows before locking target decisions."""
    from round13_i1 import check, read, predict, calibrate, RIDGE
    from round10_risk import folds
    source = slice(80, 180)
    old = read(ROOT/"results/round11/i1/protocol.json")
    fold = folds(ids[source])
    check(ids[source] == old["ids"] and fold.tolist() == old["folds"] and RIDGE == 4,
          "Source identities, folds or regularizer")
    with ZipFile(VISUAL/"paired.npz") as archive, archive.open("hist.npy") as f:
        check(np.lib.format.read_magic(f) == (1, 0), "NPY version")
        shape, fortran, dt = np.lib.format.read_array_header_1_0(f)
        check(shape == (266, 4, 13, 13) and not fortran and dt == np.int64, "R16 axes")
        stride = 4*13*13*dt.itemsize
        f.seek(80*stride, 1)
        h = np.frombuffer(f.read(100*stride), dt).reshape(100, 4, 13, 13)[:, 0]
    tp = h.diagonal(axis1=1, axis2=2)
    truth, raw = h.sum(2), h.sum(1)
    counts = np.stack([tp, raw-tp, truth-tp], 1)[:, :, :C]
    negative = truth[:, :C] == 0
    train = np.zeros(266, bool)
    train[source] = fold < 3
    cal = ~train[source]
    check(train.sum() == 60 and cal.sum() == 40 and negative[cal].sum() == 93
          and np.all(raw[:, :C] <= area[source]), "Source support")
    full, erased, only = margins.transpose(2, 0, 1)
    gates = [np.ones_like(area, bool)]
    fit = dict(folds=fold.tolist(), cuts={}, coefficients={})
    for arm, feature in zip(ARMS[1:], (None, None, full-erased, full, only)):
        if arm == "area":
            score = area
        else:
            design = x if feature is None else np.dstack((x, feature))
            _, value, _, beta = predict(design, train, counts[~cal])
            fit["coefficients"][arm] = beta.tolist()
            score = value.round(7)
        cut = calibrate(score[source][cal], area[source][cal], negative[cal], 20, True)
        check(cut[3] == 9, "Wrong source alarm budget")
        gates.append((area >= 16) & (score > cut[0]))
        fit["cuts"][arm] = cut
    gates = np.stack(gates)
    gates.setflags(write=False)
    fit.update(gates_shape=list(gates.shape), gates_hex=np.packbits(gates).tobytes().hex())
    return gates, fit, h


def interval(v):
    return [float(v[0]), *np.nanquantile(v[1:], [.025, .975]).tolist()]


def report(h, gates, w, groups):
    from round13_i1 import evaluate, check
    tp = h.diagonal(axis1=1, axis2=2)
    truth, pixels = h.sum(2), h.sum(1)
    pos = truth[:, :C] > 0
    absent = w @ (~pos).sum(1)
    info = dict(sites=len(h), map6=sum(g.startswith("MAP_6_") for g in groups),
                map8=sum(g.startswith("MAP_8_") for g in groups),
                negative=int((~pos).sum()), negative_by_class=(~pos).sum(0).tolist(),
                zero_negative_draws=int((absent == 0).sum()), arms={}, delta={})
    check(info["map6"]+info["map8"] == len(h), "Unexpected source map")
    series, alarms = {}, {}
    for arm, gate in zip(ARMS, gates):
        v, alarm = evaluate(tp, truth, pixels, gate, w)
        a41 = (~pos) & gate & (pixels[:, :C] >= 41)
        v["alarms"] = w @ alarm.sum(1)
        v["alarms41"] = w @ a41.sum(1)
        v["negative_fpr"][absent == 0] = np.nan
        v["negative_fpr41"] = 100*v["alarms41"]/np.where(absent > 0, absent, np.nan)
        names = ["alarms", "negative_fpr", "positive_recall", "positive_iou", "mask11",
                 "alarms41", "negative_fpr41", "tp", "fp"]
        series[arm] = {k:v[k] for k in names}
        alarms[arm] = alarm
        recall = ((tp[:, :C]*gate/truth[:, :C].clip(1)).sum(0)*100/pos.sum(0).clip(1))
        info["arms"][arm] = dict(metrics={k:interval(v[k]) for k in names},
            alarms_by_class=alarm.sum(0).tolist(), recall_by_class=recall.tolist(),
            retained_nonempty=int((gate & (pixels[:, :C] > 0)).sum()),
            admitted_positive=int((gate & pos).sum()))
    info["unchanged_miou13"] = interval(v["miou13"])
    for arm in ("geometry", "area", "full", "only", "all"):
        info["delta"][arm] = {k:interval(s-series[arm][k]) for k,s in series["removal"].items()}
    a, b = alarms["geometry"], alarms["removal"]
    info["added"] = ((~a) & b).sum(0).tolist()
    info["withdrawn"] = (a & (~b)).sum(0).tolist()
    dx = info["delta"]["geometry"]
    info["point_criterion"] = bool(dx["alarms"][0] < 0 and dx["positive_recall"][0] >= 0)
    return info


def run(verify):
    from round13_i1 import read, check, write, same, digest
    from round16_labels import jobs, verify as verify_counts
    rows, parts, classes, area, geometry17, margins = inputs()
    check(read(OUT/"design.json")["arms"] == ARMS, "Changed design")
    gates, fit, source = fit_source([r["key"] for r in rows], area, geometry17, margins)
    # Target evaluation starts here, after the read-only gate tensor has been serialized.
    _, meta = jobs(VISUAL, Path("."))
    with np.load(VISUAL/"paired.npz", allow_pickle=False) as z:
        raw = dict(z)
    verify_counts(raw, meta)
    h = raw["hist"][:, 0]
    check(np.array_equal(source, h[parts == "dense"]) and digest(VISUAL/"paired.npz")
          == read(VISUAL.parent/"metrics.json")["quality"]["paired"], "Native counts changed")
    sources = ("round10_presence", "round13_i1", "round18_clip_extract", "round16_labels")
    results = dict(arms=ARMS, classes=classes, code=stamp(Path(__file__)),
                   sources={k:stamp(Path(__file__).with_name(k+".py")) for k in sources},
                   design=stamp(OUT/"design.json"), features=digest(OUT/"paired.npz"),
                   counts=digest(VISUAL/"paired.npz"), weights=WEIGHTS, fit=fit,
                   seed=SEED, draws=DRAWS, strata={})
    rng = np.random.default_rng(SEED)
    weights = {}
    for k, n in (("syn", 80), ("replica", 86)):
        weights[k] = np.vstack((np.ones(n), rng.multinomial(n, np.full(n, 1/n), DRAWS)))
    weights["pooled"] = np.hstack((weights["syn"], weights["replica"]))
    for k, w in weights.items():
        idx = np.flatnonzero(parts != "dense" if k == "pooled" else parts == k)
        stats = report(h[idx], gates[:, idx], w, [rows[i]["group"] for i in idx])
        results["strata"][k] = stats
        print(k, "removal minus geometry", stats["delta"]["geometry"],
              "criterion", stats["point_criterion"], flush=True)
    if verify:
        same(results, read(OUT/"metrics.json"))
        print("PASS d18 inputs, source-only fits, all gates, strata, contrasts and intervals")
    else:
        write(OUT/"metrics.json", results)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score", "verify"))
    run(parser.parse_args().stage == "verify")
