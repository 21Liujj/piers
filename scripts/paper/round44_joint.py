"""Check the matched 2x2x2 design and replay a label-free pilot, not an accuracy run."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

import numpy as np
from PIL import Image

import round16_visual as visual
import round37_oof as oof
import round38_guard as guarded
from round11_orbit import periodic
from round16_visual import ROOT, Outdoor, digest, manifest, read, require, save, trace

PUBLIC = ROOT / "results/round44/joint_system"
DESIGN = PUBLIC / "design.json"
PILOT = PUBLIC / "smoke.json"
EXPECTED = "b68dfbb461cd83e521edd6c7a79bf0f298e4e0afcc61a441bf4d17cad6cecae2"


def contrasts(arms):
    signs = 2 * np.array([list(map(int, arm)) for arm in arms]) - 1
    require(len(set(arms)) == len(arms) == 8 and set(arms) == set(map("".join, product("01", repeat=3))),
            "Incomplete factorial design")
    result = {}
    for order in (1, 2, 3):
        for axes in combinations(range(3), order):
            name = ":".join(f"I{axis + 1}" for axis in axes)
            result[name] = np.prod(signs[:, axes], axis=1) / 2 ** (3 - order)
    matrix = np.stack(list(result.values()))
    require(not matrix.sum(1).any() and np.linalg.matrix_rank(matrix) == 7, "Aliased effects")
    return result


def inputs():
    require(digest(DESIGN) == EXPECTED, "Design changed")
    plan = read(DESIGN)
    geometry = plan["geometry"]
    require(geometry["circular"] == visual.LAYOUT and geometry["group_order"] == [0, 2, 1, 3]
            and np.array_equal(np.ravel(geometry["linear"]), np.rint(np.arange(12) * 1536 / 11)), "Schedule drift")
    for layout in ("linear", "circular"):
        starts = np.ravel(geometry[layout])
        columns = (starts[:, None] + np.arange(512)) % 2048
        coverage = np.bincount(columns.ravel(), minlength=2048)
        require(coverage.min() > 0 and coverage.sum() == 12 * 512, "Uncovered columns")
        print(layout, "coverage", coverage.min(), coverage.max(), "radius", np.diff(np.r_[starts, 2048]).max() // 2)
    contrasts(plan["arms"])
    rows = manifest(ROOT / "results/round10")
    items, grids, meta, hashes, ids, heads = oof.inputs()
    models = read(oof.MODEL)
    locked = read(guarded.LOCK)
    require(guarded.model() == read(guarded.MODEL) and read(guarded.LOCK)["model"] == digest(guarded.MODEL)
            and read(oof.LOCK)["model"] == digest(oof.MODEL) and models["grid"] == digest(oof.prior.GRID / "grid.npz"),
            "Text source drift")
    require([row["key"] for row in rows] == ids.tolist() and Counter(meta["part"]) == plan["cohorts"], "Cohort drift")
    samples = {}
    for row, item, grid, head in zip(rows, items, grids, heads, strict=True):
        key = row["key"]
        fit = models["heads"][head]
        require(key in fit["evaluation"] and key not in fit["train"] and len(fit["train"]) == (100 if head == 5 else 80)
            and locked["records"][key]["head"] == head and fit["beta"] > 0 and fit["alpha"] >= 0,
            "Invalid frozen head: " + key)
        samples.setdefault(row["part"], (row, item[1], grid, fit, hashes[key]))
    require(set(samples) == set(plan["cohorts"]), "Missing stratum")
    return plan, list(samples.values())


def posterior(model, path, layout, order):
    torch = model.t
    with Image.open(path) as image:
        require(image.size == (2048, 400), "Wrong RGB dimensions")
        rgb = periodic(np.asarray(image.convert("RGB")))
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float().div(255)
    tensor = ((tensor - model.engine.mean) / model.engine.std).cuda()
    model.tokens, model.pending, model.indices, model.rotations = [], [], None, 0
    for field in ("calls", "fallbacks", "max_tokens"):
        model.engine.audit[field] = 0
    if model.index:
        model.obj.vol = []
    canvases = torch.zeros((2, 13, 400, 2048), dtype=torch.float32, device="cuda")
    for position, group in enumerate(order):
        model.bank._init_output_dict_source()
        if model.index:
            model.obj.cache = {}
        canvas = canvases[position // 2]
        for frame, start in enumerate(layout[group]):
            patch = tensor.index_select(2, (model.col + 2 * start) % 4096).unsqueeze(0).contiguous()
            logits = model.model(frame, patch)[0]
            prob = logits[0].float().index_select(1, model.rows)[:, :, ::2].softmax(0).mul_(model.taper)
            length = min(512, 2048 - start)
            canvas[:, :, start:start + length].add_(prob[:, :, :length])
            if length < 512:
                canvas[:, :, :512 - length].add_(prob[:, :, length:])
            del patch, logits, prob
    model.bank._init_output_dict_source()
    if model.index:
        model.obj.cache = {}
    require(model.tokens == trace(model.arm) and not model.engine.audit["fallbacks"] and not model.pending
            and model.rotations == (32 if model.index else 0), "Memory or rotary trace mismatch")
    total = canvases[0].add_(canvases[1])
    mass = total.sum(0)
    require(bool((mass.min() > 0) & torch.isfinite(total).all()), "Invalid probability coverage")
    total.div_(mass)
    largest, winner = total.max(0, keepdim=True)
    relative = total.div_(largest).clamp_min_(1e-10).log_().clamp_min_(-16)
    encoded = relative.mul_(2048).round_().clamp_max_(-1).short().scatter_(0, winner, 0)
    require(torch.equal(encoded.argmax(0, keepdim=True), winner), "Winner drift")
    return encoded.permute(1, 2, 0).contiguous().double().div_(2048)


def corrected(logits, word, fit):
    raw = logits.argmax(-1).byte().cpu().numpy()
    proposed = oof.fuse(logits, word, fit["beta"], fit["alpha"]).cpu().numpy()
    result = guarded.guard(raw, proposed)
    eligible = np.bincount(raw.ravel(), minlength=13) >= guarded.MIN_SUPPORT
    require(eligible[result[result != raw]].all(), "Unsupported edit")
    return raw, result


def fingerprint(mask):
    require(mask.shape == (400, 2048) and mask.dtype == np.uint8 and mask.max() < 13, "Invalid mask")
    return sha256(mask.tobytes()).hexdigest()


def worker(job):
    sample, sparse, geometry = job
    row, reference, grid, fit, expected = sample
    key, path = row["key"], Path(row["path"])
    require(digest(path) == row["rgb"], "RGB drift")
    model = Outdoor("s12" if sparse else "d12")
    outputs = {}
    with model.t.no_grad():
        word = oof.upsample(grid, key)
        for circular, layout in enumerate(("linear", "circular")):
            logits = posterior(model, path, geometry[layout], geometry["group_order"])
            raw, joint = corrected(logits, word, fit)
            if circular:
                require(fingerprint(raw) == reference[visual.ARMS.index(model.arm)], "R16 drift: " + key)
            outputs[f"0{sparse}{circular}"] = fingerprint(raw)
            outputs[f"1{sparse}{circular}"] = fingerprint(joint)
        if sparse:
            outputs["half_turn"] = fingerprint(corrected(logits, word.roll(1024, 1), fit)[1])
            for shift in range(1, 11):
                outputs[f"shift_{shift}"] = fingerprint(corrected(logits, word.roll(-shift, 2), fit)[1])
        else:
            base = model.t.from_numpy(oof.prior.posterior(key, expected)).cuda().double().div_(2048)
            raw, joint = corrected(base, word, fit)
            with np.load(guarded.MASKS / (key + ".npz"), allow_pickle=False) as archive:
                original = archive["pred"]
            require(sha256(original.tobytes()).hexdigest() == read(guarded.LOCK)["records"][key]["sha"]
                    and fingerprint(raw) == reference[0] and np.array_equal(joint, original[oof.ARMS.index("joint")]),
                    "D18 or guarded R38 drift: " + key)
            outputs.update(D18=fingerprint(raw), D18T=fingerprint(joint))
    return key, outputs


def main(stage):
    plan, samples = inputs()
    print("PASS matched design, frozen inputs and heads", plan["cohorts"])
    if stage == "check":
        return
    keys = [sample[0]["key"] for sample in samples]
    protocol = dict(design=digest(DESIGN), script=digest(Path(__file__)), heads=digest(oof.MODEL),
                    guard=digest(guarded.LOCK), visual=digest(oof.prior.REFERENCE / "frozen.json"),
                    pilot="first manifest RGB per stratum, no annotations, cached text and D18", calls=3 * 4 * 12)
    if stage == "smoke":
        jobs = [(sample, sparse, plan["geometry"]) for sample in samples for sparse in (0, 1)]
        records = {key: {} for key in keys}
        with ProcessPoolExecutor(len(jobs)) as executor:
            for key, outputs in executor.map(worker, jobs):
                records[key].update(outputs)
    else:
        stored = read(PILOT)
        require(stored["protocol"] == protocol, "Changed pilot protocol")
        records = stored["records"]
    expected = set(plan["arms"]) | {"D18", "D18T", "half_turn", *oof.residual.SHIFTS}
    require(list(records) == keys, "Pilot selection drift")
    for sample in samples:
        key, reference = sample[0]["key"], sample[1]
        output = records[key]
        require(set(output) == expected and all(len(value) == 64 for value in output.values())
                and [output[name] for name in ("D18", "001", "011")] == [reference[0], reference[2], reference[3]],
                "Pilot reference mismatch")
    if stage == "smoke":
        result = dict(protocol=protocol, records=records)
        if PILOT.exists():
            require(read(PILOT) == result, "Pilot replay changed")
        else:
            save(PILOT, result)
    print("PASS", stage, keys, len(expected), "mask hashes per image; no accuracy or timing estimates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check", "smoke", "verify"])
    main(parser.parse_args().stage)