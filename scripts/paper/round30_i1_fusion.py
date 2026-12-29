"""Matched-area proposal selection and semantic/text calibration on R29 actions."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

import round29_i1_proposals as prior
from round29_proposals import GRID, nominate
from round29_i1_proposals import (FIT, TARGET, REFERENCE, ROOT, REGIONS, QUERIES, SHIFTS, SHAPE,
                                  GROUPS, compare, digest, interval, read, require, save, weights)

OUT = ROOT / "results/round30/i1_fusion"
DESIGN = "9ca0eaa3d834c2f2ccf10a3eb39a65e51cdcbaab7673dbc9910fa8dae75ea1a6"
ARMS = ["unchanged", "semantic", "text_pick", "text_gate", "joint", *SHIFTS, "all_semantic", "all_joint"]
LOCK = OUT / "decisions.json"
REPORT = OUT / "metrics.json"


def grid():
    with np.load(GRID / "grid.npz", allow_pickle=False) as archive:
        scores, _ = nominate(archive["sim"])
    cells = scores.reshape(len(scores), 5, 16, 2, 11).max(3)
    pooled = np.stack([cells[:, :2].max(1), cells[:, 2], cells[:, 3:].max(1)], axis=1)
    centered = (pooled - pooled.mean(2, keepdims=True)) / pooled.std(2, keepdims=True).clip(.001)
    return pooled.reshape(-1, 48, 11), centered.reshape(-1, 48, 11)


def nominations(areas, semantic, standardized):
    quota = semantic.reshape(-1, 3, 16, 3).sum(2)
    def choose(score):
        order = np.argsort(-score.reshape(-1, 3, 16, 3), axis=2, kind="stable")
        ranks = np.argsort(order, axis=2)
        return (ranks < quota[:, :, None, :]).reshape(semantic.shape)
    geom = np.log1p(areas)
    require(np.array_equal(choose(geom), semantic), "R29 semantic drift")
    choices = [choose(geom + standardized[:, :, (QUERIES + offset) % 11]) for offset in range(11)]
    all_regions = np.ones_like(semantic)
    votes = np.stack([np.zeros_like(semantic), semantic, choices[0], semantic, *choices,
                      all_regions, all_regions], axis=1)
    require(votes.shape == (266, len(ARMS), 48, 3) and np.all(
        votes[:, 1:-2].reshape(266, -1, 3, 16, 3).sum(3) == quota[:, None]), "Unequal footprints")
    return votes


def predictors(data, areas):
    owner, region, dest = (data[name] for name in ("owner", "region", "dest"))
    original = np.log1p(areas[owner, region, dest])
    global_area = np.log1p(areas.sum(1)[owner, dest])
    index = (owner * 48 + region) * 3 + dest
    added = np.log1p(np.bincount(index, weights=data["raw"])[index])
    confidence = ((data["group"] // 2) % 8 + .5) / 8
    return np.column_stack([np.eye(13)[data["src"]], np.eye(3)[dest], np.eye(3)[region // 16],
        confidence, confidence ** 2, original, global_area, added, np.log1p(data["raw"]),
        added - original, confidence * original])


def prompt_features(data, geom, raw, standard, shift):
    if shift is None:
        return geom
    address = (data["owner"], data["region"], (data["dst"] + shift) % 11)
    contrast = standard[address]
    return np.column_stack([geom, contrast, raw[address], contrast * geom[:, 21]])


def logistic(design, successes, trials):
    require(np.all((successes >= 0) & (successes <= trials)), "Invalid binomial counts")
    def objective(beta):
        logits = design @ beta
        errors = trials * expit(logits) - successes
        loss = (trials @ np.logaddexp(0., logits) - successes @ logits) / 32
        gradient = design.T @ errors / 32
        gradient[1:] += 4 * beta[1:]
        return loss + 2 * (beta[1:] @ beta[1:]), gradient
    result = minimize(objective, np.zeros(design.shape[1]), method="L-BFGS-B", jac=True,
                      options={"gtol": 1e-8, "ftol": 1e-15, "maxiter": 500})
    require(result.success and np.abs(result.jac).max() < .001, "Unconverged source fit: " + result.message)
    return result.x


def unlabelled(train):
    with np.load(TARGET, allow_pickle=False) as archive:
        keys, raw, sizes = (archive[name] for name in ("keys", "raw", "sizes"))
    region, group = np.divmod(keys, GROUPS)
    src, dest, _, _ = np.unravel_index(group, SHAPE)
    return dict(owner=np.repeat(np.flatnonzero(~train), sizes), raw=raw, region=region, group=group,
                src=src, dst=QUERIES[dest], dest=dest)


def freeze_models(train, votes, areas, tasks, meta):
    require(digest(OUT / "design.json") == DESIGN and read(OUT / "design.json")["arms"] == ARMS,
            "R30 design mismatch")
    fit = prior.ledger(FIT, tasks, train, meta, 1, False)
    require(compare(prior.fit(fit), read(prior.LOCK)), "R29 source changed")
    data = unlabelled(train)
    raw, standard = grid()
    proposals = nominations(areas, votes[:, 1], standard)
    base = fit["hist"].sum(0)
    tp = base.diagonal()
    union = base.sum(0) + base.sum(1) - tp
    iou = tp / union
    labels = fit["counts"][:, :13]
    index = np.arange(len(labels))
    total, win, harm = labels.sum(1), labels[index, fit["dst"]], labels[index, fit["src"]]
    geom_train, geom_test = predictors(fit, areas), predictors(data, areas)
    src, dst = data["src"], data["dst"]
    models, gates = {}, []
    for key, shift in zip(["semantic", "aligned", *SHIFTS], [None, *range(11)], strict=True):
        source = prompt_features(fit, geom_train, raw, standard, shift)
        test = prompt_features(data, geom_test, raw, standard, shift)
        center, scale = source.mean(0), source.std(0).clip(.001)
        design = np.column_stack([np.ones(len(source)), (source - center) / scale])
        beta = logistic(design, win, total)
        gamma = logistic(design, harm, total - win)
        matrix = np.column_stack([np.ones(len(test)), (test - center) / scale])
        correct = expit(matrix @ beta)
        harmed = (1 - correct) * expit(matrix @ gamma)
        gain = ((1 + iou[dst]) * correct - iou[dst]) / union[dst]
        gain += (iou[src] - (1 + iou[src]) * harmed) / union[src]
        require(np.isfinite(gain).all() and np.all(correct + harmed <= 1 + 1e-12), "Bad posterior")
        gates.append(gain > 0)
        models[key] = dict(mean=center.tolist(), scale=scale.tolist(), win=beta.tolist(), harm=gamma.tolist())
    accepted = np.stack([gates[0], gates[0], gates[0], gates[1], *gates[1:], gates[0], gates[1]])
    active = proposals[data["owner"], :, data["region"], data["dest"]].T & accepted
    require(not active[0].any() and active.shape == (len(ARMS), len(src)), "Misaligned decisions")
    lock = dict(design=DESIGN, code=digest(Path(__file__)), parent=digest(prior.LOCK), target=digest(TARGET),
        arms=ARMS, models=models, proposals=np.packbits(proposals).tobytes().hex(),
        shape=list(active.shape), packed=np.packbits(active).tobytes().hex())
    return lock, data, proposals, active


def evaluate(subset, base, areas, data, proposals, active):
    selected = subset[data["owner"]]
    owner = (subset.cumsum() - 1)[data["owner"][selected]]
    src, dst = data["src"][selected], data["dst"][selected]
    counts = data["counts"][selected, :13]
    before = base[subset]
    draws = weights(len(before))
    no_prediction = areas[subset].sum(1) == 0
    series, results = {}, {}
    for position, name in enumerate(ARMS):
        choose = active[position, selected]
        moved = counts * choose[:, None]
        hist = before.copy()
        columns = hist.transpose(0, 2, 1)
        np.add.at(columns, (owner, src), -moved)
        np.add.at(columns, (owner, dst), moved)
        def count(classes):
            return np.bincount(owner, weights=moved[np.arange(len(owner)), classes], minlength=len(before))
        won, harmed = count(dst), count(src)
        require(hist.min() >= 0 and np.array_equal(hist.sum(2), before.sum(2)) and
                np.array_equal(np.trace(hist - before, axis1=1, axis2=2), won - harmed), "Count mismatch")
        series[name], results[name] = prior.measures(hist, before, data["raw"][selected][choose].sum(),
            moved.sum(), won, harmed, no_prediction, draws)
        requests = proposals[subset, position]
        results[name].update(windows=int(requests.any(2).sum()),
            area=int((requests.sum(2) @ np.bincount(REGIONS.ravel())).sum()),
            unseen_valid=int(moved[data["group"][selected] % 2 == 0].sum()))
    series["shift_median"] = {field: np.median([series[name][field] for name in SHIFTS], axis=0)
                              for field in series["joint"]}
    results["shift_median"] = {}
    for name, fields in series.items():
        results[name].update({field: interval(values) for field, values in fields.items()})
    deltas = {name: {field: interval(values - series[name][field]) for field, values in series["joint"].items()}
              for name in ("unchanged", "semantic", "shift_median", "text_pick", "text_gate")}
    return dict(arms=results, joint_minus=deltas, images=len(before))


def run(stage):
    train, votes, areas, tasks, meta = prior.inputs()
    record, raw, proposals, active = freeze_models(train, votes, areas, tasks, meta)
    if stage == "freeze":
        save(LOCK, record)
        print("PASS locked", active.shape, "unique per-query area totals", np.unique(
              (proposals[~train, 1:-2].sum(3) @ np.bincount(REGIONS.ravel())).sum(0)))
        return
    require(compare(record, read(LOCK)), "Changed R30 model or actions")
    data = prior.ledger(TARGET, tasks, ~train, meta, 1, False)
    require(all(np.array_equal(data[key], values) for key, values in raw.items()), "R29 action mismatch")
    with np.load(REFERENCE / "paired.npz", allow_pickle=False) as archive:
        ref = dict(archive)
    prior.verify_reference(ref, meta)
    base = ref["hist"][:, 0]
    require(np.array_equal(data["hist"], base[~train]), "Reference mismatch")
    groups = {}
    for part in ("dense", "syn", "replica"):
        subset = ~train & (np.asarray(meta["part"]) == part)
        body = evaluate(subset, base, areas, data, proposals, active)
        groups[part] = body
        for name in [*ARMS[:5], "shift_median", *ARMS[-2:]]:
            print(part, name, {key: round(body["arms"][name][key][0], 5)
                  for key in ("focus", "full", "net", "recall", "alarms", "new_hits")})
        print("joint vs controls", {key: np.round(values["focus"], 5).tolist()
              for key, values in body["joint_minus"].items()})
    ref = groups["dense"]["joint_minus"]
    passed = all(ref[name]["focus"][1] > 0 for name in ("unchanged", "semantic", "shift_median"))
    result = dict(groups=groups, decisions=digest(LOCK), reference=digest(REFERENCE / "paired.npz"),
        screen=bool(passed and ref["unchanged"]["full"][0] >= 0 and ref["unchanged"]["alarms"][0] <= 0))
    if stage == "score":
        save(REPORT, result)
    else:
        require(compare(result, read(REPORT)), "R30 verification mismatch")
    print("PASS", stage, "screen", result["screen"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score", "verify"])
    run(parser.parse_args().stage)