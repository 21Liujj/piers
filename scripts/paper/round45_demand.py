"""Budgeted RGB acquisition on the frozen R44 sparse circular path."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image

import round44_cost as cost
import round44_predict as parent
from round44_predict import ROOT, Outdoor, corrected, digest, fingerprint, guarded, oof, read, require, save

PUBLIC = ROOT / "results/round45/i1_demand"
OUT = ROOT / "runs/round45/i1_demand"
DESIGN = PUBLIC / "design.json"
EXPECTED = "efba428d8195dcacfd6e5dfac599f832231b05b9b3214df76b8facd2c9f83fd7"
SPEC = PUBLIC / "protocol.json"
LOCK = PUBLIC / "predictions.json"
ARMS = read(DESIGN)["arms"]
POLICIES = ("active", "uniform", "low")


def inputs():
    require(digest(DESIGN) == EXPECTED and len(set(ARMS)) == 18, "Different R45 design")
    protocol, tasks = parent.inputs()
    require(protocol == read(parent.PROTOCOL) and read(parent.LOCK)["protocol"] == digest(parent.PROTOCOL)
            and read(cost.ONLINE)["lock"] == digest(parent.LOCK), "Different visual or text references")
    spec = dict(design=EXPECTED, code=digest(Path(__file__)), cost=digest(Path(cost.__file__)),
                r44=digest(parent.PROTOCOL), online=digest(cost.ONLINE), arms=ARMS, heads=digest(oof.MODEL),
                inputs=protocol["inputs"], checkpoint=protocol["checkpoint"], clip=protocol["clip"],
                visual_calls=266 * 12, views_per_image=dict(active=40, low=40, uniform=40, full=160))
    return spec, [(row, fit) for row, _, _, fit in tasks]


def possible(torch, logits, fit):
    winner = logits.argmax(-1)
    eligible = torch.bincount(winner.flatten(), minlength=13) >= guarded.MIN_SUPPORT
    text = torch.arange(13, device=logits.device) < 11
    channels = (winner < 11).unsqueeze(-1).int() + text.int()
    bound = channels.double().mul_(fit["alpha"] * np.sqrt(7))
    return ((logits < 0) & eligible & (-fit["beta"] * logits <= bound)).any(-1)


def cell_counts(mask):
    return mask.reshape(5, 80, 32, 64).sum((1, 3)).cpu().numpy()


def select(key, policy, counts=None):
    phase = sha256(("r45/" + key).encode()).digest()[0] % 4
    offsets = (np.arange(4) + phase) % 4
    if policy == "uniform":
        return np.tile(np.arange(0, 32, 4) + phase, (5, 1))
    require(policy in ("active", "low") and counts.shape == (5, 32), "Unknown policy or coverage")
    values = counts.reshape(5, 8, 4)[:, :, offsets]
    ranks = values.argmax(2) if policy == "active" else values.argmin(2)
    return 4 * np.arange(8) + offsets[ranks]


def write_mask(columns):
    cells = np.zeros((5, 32), bool)
    cells[np.arange(5)[:, None], columns] = True
    require(np.all(cells.reshape(5, 8, 4).sum(2) == 1), "Wrong acquisition budget")
    return cells.repeat(80, axis=0).repeat(64, axis=1)


def crops(torch, rgb, columns):
    image = torch.from_numpy(rgb).cuda()
    axis = torch.arange(128, device=image.device)
    top = (torch.arange(5, device=image.device) * 80 - 24).clamp(0, 272)
    rows = (top[:, None] + axis)[:, None, :, None]
    left = torch.from_numpy(columns).cuda() * 64 - 32
    cols = ((left[:, :, None] + axis) % 2048)[:, :, None, :]
    return image[rows, cols]


def interpolate(similarities, columns):
    require(similarities.shape == (5, 8, 11) and np.isfinite(similarities).all(), "Wrong sparse similarities")
    values = similarities.astype(np.float64)
    values -= values.mean(2, keepdims=True)
    values = (values - values.mean(1, keepdims=True)) / values.std(1, keepdims=True).clip(.001)
    axis = np.arange(32)
    result = np.empty((5, 32, 11), np.float64)
    for band, selected in enumerate(columns):
        right = np.searchsorted(selected, axis, side="right") % 8
        left = (right - 1) % 8
        fraction = ((axis - selected[left]) % 32) / ((selected[right] - selected[left]) % 32)
        result[band] = values[band, left] + fraction[:, None] * (values[band, right] - values[band, left])
    require(np.abs(result).max() <= np.sqrt(7) + 1e-10, "Text amplitude bound")
    return result


def encode(torch, text, rgb, columns, check=False):
    selected = crops(torch, rgb, columns)
    if check:
        all_crops = cost.clip.windows(torch.from_numpy(rgb).cuda().unsqueeze(0))[0]
        require(torch.equal(selected, all_crops[np.arange(5)[:, None], columns]), "Misaligned RGB crops")
    batch = selected.flatten(0, 1).permute(0, 3, 1, 2).float().div_(255)
    require(batch.shape == (40, 3, 128, 128), "Wrong number of CLIP views")
    views = torch.nn.functional.interpolate((batch - text.mean) / text.std, size=(224, 224), mode="bicubic",
                                            align_corners=False, antialias=True)
    sim = (text.net.encode_image(views, normalize=True) @ text.words.T).cpu().numpy().reshape(5, 8, 11)
    grid = interpolate(sim, columns)
    padded = np.pad(grid, ((0, 0), (1, 1), (0, 0)), mode="wrap")
    tensor = torch.from_numpy(padded).cuda().permute(2, 0, 1).unsqueeze(0)
    up = torch.nn.functional.interpolate(tensor, size=(400, 2176), mode="bilinear", align_corners=False)
    return up[0, :, :, 64:-64].permute(1, 2, 0).contiguous()


def infer(model, text, rgb, key, fit, arm):
    if arm in ("raw", "full"):
        return cost.infer(model, text, "011" if arm == "raw" else "111", rgb, fit)
    logits = cost.quantize(cost.visual_scores(model, rgb, "011"))
    policy = arm.removesuffix("_spread")
    counts = None if policy == "uniform" else cell_counts(possible(model.t, logits, fit))
    columns = select(key, policy, counts)
    raw, result = corrected(logits, encode(model.t, text, rgb, columns), fit)
    return result if arm.endswith("_spread") else np.where(write_mask(columns), result, raw)


def predict(model, text, row, fit, references, check):
    key = row["key"]
    path = Path(row["path"])
    require(digest(path) == row["rgb"] and key in fit["evaluation"] and key not in fit["train"], "RGB or head drift")
    with Image.open(path) as image:
        rgb = np.array(image.convert("RGB"))
    torch = model.t
    logits = cost.quantize(cost.visual_scores(model, rgb, "011"))
    permitted = possible(torch, logits, fit)
    counts = cell_counts(permitted)
    bound = permitted.cpu().numpy()
    choices = {policy: select(key, policy, counts) for policy in POLICIES}
    masks = {"raw": logits.argmax(-1).byte().cpu().numpy()}
    raw = masks["raw"]
    require(fingerprint(raw) == references["011"], "Different raw visual prediction: " + key)
    if check:
        values = logits.cpu().numpy()
        allowed = np.bincount(raw.ravel(), minlength=13) >= 16
        expected = np.zeros_like(bound)
        for category in np.flatnonzero(allowed):
            limit = fit["alpha"] * np.sqrt(7) * ((raw < 11).astype(int) + int(category < 11))
            expected |= (raw != category) & (-fit["beta"] * values[:, :, category] <= limit)
        require(np.array_equal(expected, bound), "Competitor bound mismatch")
    for policy, columns in choices.items():
        write = write_mask(columns)
        word = encode(torch, text, rgb, columns, check)
        spread = corrected(logits, word, fit)[1]
        require(not ((spread != raw) & ~bound).any(), "Possible set missed an edit")
        masks[policy] = np.where(write, spread, raw)
        if policy != "low":
            masks[policy + "_spread"] = spread
        if policy == "active":
            for shift, name in enumerate(oof.residual.SHIFTS, 1):
                proposal = corrected(logits, word.roll(-shift, 2), fit)[1]
                require(not ((proposal != raw) & ~bound).any(), "Shift bound violation")
                masks[name] = np.where(write, proposal, raw)
        del word
    masks["full"] = corrected(logits, text.encode(torch, rgb), fit)[1]
    require(fingerprint(masks["full"]) == references["111"], "Different full text prediction: " + key)
    masks["full_active"] = np.where(write_mask(choices["active"]), masks["full"], raw)
    outputs = np.stack([masks[name] for name in ARMS])
    return outputs, dict(sha=[fingerprint(mask) for mask in outputs], counts=counts.tolist(),
                         columns={name: cols.tolist() for name, cols in choices.items()})


def worker(job):
    rank, tasks, smoke = job
    references = read(cost.ONLINE)["records"]
    model = Outdoor("s12")
    results, samples = {}, []
    with model.t.no_grad():
        text = cost.OnlineText(model.t)
        for step, (row, fit) in enumerate(tasks, 1):
            outputs, record = predict(model, text, row, fit, references[row["key"]], smoke)
            if not smoke:
                with (OUT / (row["key"] + ".npz")).open("xb") as stream:
                    np.savez_compressed(stream, pred=outputs)
            results[row["key"]] = record
            if not smoke and rank in (0, 1) and (step == 2 or step % 4 == 0):
                line = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used",
                                                "--format=csv,noheader,nounits"], text=True)
                samples.append(list(map(int, line.split(","))))
                print("GPU %, MiB", samples[-1], flush=True)
    return results, samples


def verify(spec):
    locked = read(LOCK)
    require(spec == read(SPEC) and locked["protocol"] == digest(SPEC), "Protocol drift")
    references = read(cost.ONLINE)["records"]
    require(list(locked["records"]) == [row["key"] for row in spec["inputs"]], "Order drift")
    for key, record in locked["records"].items():
        counts = np.asarray(record["counts"])
        require(counts.shape == (5, 32) and counts.min() >= 0 and counts.max() <= 5120, "Invalid counts")
        for policy in POLICIES:
            require(select(key, policy, counts).tolist() == record["columns"][policy], "Selection drift")
        require(len(record["sha"]) == len(ARMS) and record["sha"][:2] ==
                [references[key]["011"], references[key]["111"]], "Unpaired anchors")
    return locked["records"]


def run(stage, workers):
    spec, tasks = inputs()
    if stage == "verify":
        print("PASS paired selection and references", len(verify(spec)))
        return
    smoke = stage == "smoke"
    if smoke:
        tasks = [next(task for task in tasks if task[0]["part"] == part) for part in parent.PLAN["cohorts"]]
        workers = len(tasks)
    else:
        require(not SPEC.exists() and not LOCK.exists() and not OUT.exists() and 1 <= workers <= 16, "Existing output or bad worker count")
        OUT.mkdir(parents=True)
        save(SPEC, spec)
    records, samples = {}, []
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as executor:
        for future in as_completed([executor.submit(worker, (rank, tasks[rank::workers], smoke)) for rank in range(workers)]):
            batch, readings = future.result()
            records.update(batch)
            samples.extend(readings)
            print("images", len(records), flush=True)
    elapsed = time.monotonic() - start
    ordered = {row["key"]: records[row["key"]] for row, _ in tasks}
    if not smoke:
        save(LOCK, dict(protocol=digest(SPEC), workers=workers, elapsed_s=elapsed, samples=samples, records=ordered))
        verify(spec)
    print("PASS", stage, len(ordered), "images", len(ARMS), "arms", round(elapsed, 2), "s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "freeze", "verify"])
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    run(args.stage, args.workers)