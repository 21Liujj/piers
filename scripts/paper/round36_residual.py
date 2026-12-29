"""Winner-preserving semantic baseline plus one source-fitted text residual."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import time

import numpy as np

import round35_calibration as prior
from round11_active import ROOT, digest, read, require
from round11_lite import save
from round20_i1_wild import compare

PUBLIC = ROOT / "results/round36/i1_residual"
MASKS = ROOT / "runs/round36/i1_residual"
DESIGN = "45a520eb781d9e617b9a43ee111eea7184ecf879b12672302be2778fcceed201"
MODEL = PUBLIC / "model.json"
LOCK = PUBLIC / "predictions.json"
SHIFTS = ["shift_" + str(index) for index in range(1, 11)]
ARMS = ["raw", "joint", "top2", "half_turn", *SHIFTS]


def fit(train, scores, ids):
    require(digest(PUBLIC / "design.json") == DESIGN, "R36 design changed")
    old = read(prior.MODEL)
    require(digest(prior.FIT) == old["fit"] and old["posterior"] == digest(prior.LOCK)
            and old["grid"] == digest(prior.GRID / "grid.npz")
            and old["code"] == digest(Path(prior.__file__)), "R35 source mismatch")
    with np.load(prior.FIT, allow_pickle=False) as data:
        require(data["ids"].tolist() == ids[train].tolist(), "Different R35 split")
        valid = data["labels"] < 13
        labels = data["labels"][valid]
        logits = data["values"][valid].astype(float) / 2048
    word = np.stack([prior.signal(grid, "joint", *prior.positions(key))
                     for key, grid in zip(ids[train], scores[train], strict=True)])[valid]
    beta = prior.inverse_temp(logits, labels)
    require(beta == old["beta"] and beta > 0, "Wrong semantic temperature")
    alpha = prior.multiplier(logits * beta, labels, word)
    return dict(design=DESIGN, source=digest(prior.MODEL), beta=beta, alpha=alpha, arms=ARMS,
                code=digest(Path(__file__)), count=len(logits), signals=11, classes=13)


def fuse(logits, text, beta, alpha, top_two=False):
    """Apply centered localization scores to the first eleven channels of one HWC panorama."""
    import torch

    require(logits.shape[-1] == 13 and text.shape == (*logits.shape[:-1], 11), "Channel layout")
    fused = logits * beta
    fused[..., :11].add_(text, alpha=alpha)
    if top_two:
        winner = logits.argmax(-1, keepdim=True)
        second = logits.scatter(-1, winner, -torch.inf).argmax(-1, keepdim=True)
        keep = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, winner, True).scatter_(-1, second, True)
        fused.masked_fill_(~keep, -torch.inf)
    return fused.argmax(-1).byte()


def predict(job):
    import torch
    from torch.nn import functional

    rows, model = job
    records = {}
    with torch.inference_mode():
        for key, expected, reference, grid in rows:
            raw = prior.posterior(key, expected)
            logits = torch.from_numpy(raw).cuda().double().div_(2048)
            padded = np.pad(grid, ((0, 0), (1, 1), (0, 0)), mode="wrap")
            tensor = torch.from_numpy(padded).cuda().permute(2, 0, 1).unsqueeze(0)
            up = functional.interpolate(tensor, size=(400, 2176), mode="bilinear", align_corners=False)
            word = up[0, :, :, 64:-64].permute(1, 2, 0).contiguous()
            args = model["beta"], model["alpha"]
            masks = [logits.argmax(-1).byte(), fuse(logits, word, *args), fuse(logits, word, *args, top_two=True),
                     fuse(logits, word.roll(1024, 1), *args)]
            masks.extend(fuse(logits, word.roll(-shift, 2), *args) for shift in range(1, 11))
            pred = torch.stack(masks).cpu().numpy()
            require(sha256(pred[0].tobytes()).hexdigest() == reference, "Different d18 reference")
            yy, xx = prior.positions(key)
            for position, name in enumerate(ARMS):
                if name in ("raw", "top2"):
                    continue
                expected_logits = raw[yy, xx].astype(float) * (args[0] / 2048)
                expected_logits += prior.signal(grid, name, yy, xx) * args[1]
                require(np.array_equal(pred[position, yy, xx], expected_logits.argmax(1)), "Text alignment drift")
            with (MASKS / (key + ".npz")).open("xb") as stream:
                np.savez_compressed(stream, pred=pred)
            records[key] = sha256(pred.tobytes()).hexdigest()
    return records


def run(stage, workers):
    train, items, scores, meta, hashes = prior.inputs()
    model = fit(train, scores, np.asarray(meta["ids"]))
    if stage == "fit":
        save(MODEL, model)
        print("PASS R36 fit", model["count"], model["beta"], model["alpha"])
        return
    require(compare(model, read(MODEL)), "R36 fitted residual differs")
    if stage == "verify":
        print("PASS R36 shared coefficient", model["alpha"])
        return
    require(1 <= workers <= 12 and not LOCK.exists(), "Concurrency or lock")
    rows = [(item[0], hashes[item[0]], item[1][0], scores[index])
            for index, item in enumerate(items) if not train[index]]
    if stage == "smoke":
        import torch
        values = torch.tensor([[[0., -.05, -.1] + [-2.] * 10]], dtype=torch.float64)
        word = torch.tensor([[[0., 1., 3.] + [0.] * 8]], dtype=torch.float64)
        for alpha, restricted, target in [(0., False, 0), (.2, False, 2), (.2, True, 1)]:
            require(fuse(values, word, 1., alpha, restricted).item() == target, "Wrong ranking")
        print("PASS identity, all-channel flip and restricted alternative")
        return
    MASKS.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    hashes = {}
    with ProcessPoolExecutor(workers) as pool:
        for block in pool.map(predict, [(rows[rank::workers], model) for rank in range(workers)]):
            hashes.update(block)
    require(set(hashes) == {row[0] for row in rows} and len(rows) == 206, "Incomplete prediction cohort")
    save(LOCK, dict(model=digest(MODEL), records=hashes, workers=workers, elapsed_s=time.monotonic() - start))
    print("PASS", len(hashes), "images x", len(ARMS), "frozen masks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "smoke", "predict", "verify"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.stage, args.workers)