"""Conditional joint action model on the fixed round-5 proposal pool.

Only training reads source labels. Prediction never loads labels or void masks.
Run from the research checkout with its round-5 data, see docs/round6.md.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
R5 = ROOT / "runs/round5"
SOURCE = ROOT.parent / "piers-main/runs/I1-reliable-20261107_1535/source_calibration"
SCORER = ROOT.parent / "piers-main/runs/DENSEPASS-PAIRED-COMPLETE-V3-20261109-r1"
SEM = [*range(8), *range(18, 26)]
TXT = list(range(8, 15))
MODES = ("semantic", "text", "add", "bilinear", "mlp")
SEEDS = (1234, 2345, 3456)
TEMPS = (.5, .75, 1., 1.25, 1.5, 2., 2.5, 3., 4.)
NAMES = ("p_a p_b margin entropy near_a near_b wide_a wide_b text_views text_sam_min "
         "text_dino_min text_sam_max text_dino_max competing_labels other_best mask_purity "
         "semantic_recall area_log a_votes b_votes direction_gap window_spread best_support "
         "worst_support center_support one_view_advantage").split()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, obj):
    with path.open("x", encoding="utf8") as handle:
        json.dump(obj, handle, indent=2, allow_nan=False)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evidence(profile, key):
    path = R5 / profile / (key + ".npz")
    meta = read(path.with_suffix(".json"))
    if sha(path) != meta["cache_sha256"] or meta["ground_truth_reads"] or meta["weights_updated"]:
        raise ValueError(f"Untrusted feature cache: {key}")
    with np.load(path, allow_pickle=False) as f:
        d = dict(f)
    flat = d["flat"]
    if (d["x"].shape != (len(flat), 26) or not np.isfinite(d["x"]).all()
            or (np.diff(flat) <= 0).any() or (d["proposal"] == d["base"].ravel()[flat]).any()):
        raise ValueError(f"Invalid actions: {key}")
    return d


def split(row):
    if row["split"] == "source-validation":
        return "validation"
    if row["split"] != "source-fit":
        raise ValueError("Not a source example")
    return "calibration" if row["source_city"] in {"bochum", "hamburg", "ulm"} else "fit"


def source_gt(label):
    path = Path(label["calibration_GT13_path"])
    if (not path.resolve().is_relative_to(SOURCE / "labels" / label["role"])
            or sha(path) != label["calibration_GT13_sha256"]):
        raise ValueError("Label identity mismatch")
    return np.asarray(Image.open(path))


def make_data(out):
    out.mkdir(parents=True, exist_ok=False)
    if read(R5 / "protocol.json")["fields"] != NAMES:
        raise ValueError("Feature schema mismatch")
    labels = {x["image_id"]: x for x in read(SOURCE / "calibration_labels.json")["images"]}
    groups, parts = {}, {"fit": [], "calibration": []}
    for row in read(R5 / "source/inputs.json"):
        name, key = split(row), row["image_id"]
        if groups.setdefault(row["source_RGB_sha256"], name) != name:
            raise ValueError("Shared source scene across splits")
        if name == "validation":
            continue
        lab = labels[key]
        if lab["role"] != "fit" or lab["source_original_id"] != row["source_original_id"]:
            raise ValueError("Invalid training group")
        d = evidence("source", key)
        y = source_gt(lab).ravel()[d["flat"]]
        a, b = d["proposal"], d["base"].ravel()[d["flat"]]
        valid = y != 255
        # All valid proposals. No label-dependent sampling or class reweighting.
        target = np.where(y == a, 0, np.where(y == b, 1, 2))
        parts[name].append((d["x"][valid], target[valid]))
    if [list(groups.values()).count(s) for s in ("fit","calibration","validation")] != [60,12,30]:
        raise ValueError("Unexpected source groups")
    counts = {}
    for name, blocks in parts.items():
        x, y = (np.concatenate(v) for v in zip(*blocks))
        np.savez(out / f"{name}.npz", x=x[:, SEM + TXT], y=y)
        counts[name] = np.bincount(y, minlength=3).tolist()
    save(out / "protocol.json", dict(groups=groups, counts=counts, features=NAMES, sem=SEM, txt=TXT,
         seeds=SEEDS, modes=MODES, temperatures=TEMPS, steps=1400, batch=8192, lr=.002,
         lambda_text=1., code=sha(Path(__file__)), torch=torch.__version__,
         data={s:sha(out / f"{s}.npz") for s in parts}))
    print(counts, flush=True)


class Joint(nn.Module):
    """Two logits relative to neither. Interactions are rank <= 24 per logit."""
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode == "mlp":
            self.mlp = nn.Sequential(nn.Linear(23, 24), nn.SiLU(), nn.Linear(24, 2))
        else:
            self.s = nn.Sequential(nn.Linear(16, 24), nn.SiLU())
            self.t = nn.Sequential(nn.Linear(7, 24), nn.SiLU())
            self.head = nn.Linear(48, 2)
            if mode == "bilinear":
                self.cross = nn.Linear(24, 2, bias=False)

    def forward(self, x):
        if self.mode == "mlp":
            z = self.mlp(x)
        else:
            s, t = self.s(x[:, :16]), self.t(x[:, 16:])
            if self.mode == "semantic":
                t = torch.zeros_like(t)
            elif self.mode == "text":
                s = torch.zeros_like(s)
            z = self.head(torch.cat([s, t], 1))
            if self.mode == "bilinear":
                z = z + self.cross(s * t)
        return torch.cat([z, torch.zeros_like(z[:, :1])], 1)


def train(out, seed, device):
    cfg = read(out / "protocol.json")
    if seed not in SEEDS or sha(Path(__file__)) != cfg["code"]:
        raise ValueError("Source code or seed changed")
    folder = out / str(seed)
    folder.mkdir()

    def batch(name):
        path = out / f"{name}.npz"
        if sha(path) != cfg["data"][name]:
            raise ValueError("Source data changed")
        with np.load(path) as d:
            return torch.tensor(d["x"], device=device, dtype=torch.float32), torch.tensor(
                d["y"], device=device, dtype=torch.long)

    x, y = batch("fit")
    cx, cy = batch("calibration")
    mu, std = x.mean(0), x.std(0).clamp_min(.01)
    x, cx = (x - mu) / std, (cx - mu) / std
    torch.use_deterministic_algorithms(True)
    report = {}
    for mode in MODES:
        torch.manual_seed(seed)
        net = Joint(mode).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=.001)
        rng = torch.Generator(device=device).manual_seed(seed)
        for _ in range(cfg["steps"]):
            idx = torch.randint(len(y), (cfg["batch"],), generator=rng, device=device)
            loss = nn.functional.cross_entropy(net(x[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.inference_mode():
            z = net.eval()(cx)
            nll = [nn.functional.cross_entropy(z / t, cy).item() for t in TEMPS]
        temperature = TEMPS[int(np.argmin(nll))]
        file = folder / (mode + ".pt")
        torch.save(dict(state=net.state_dict(), mu=mu, std=std, t=temperature), file)
        report[mode] = dict(temperature=temperature, nll=nll, sha=sha(file),
                            params=sum(p.numel() for p in net.parameters()))
        print(seed, mode, temperature, min(nll), flush=True)
    save(folder / "frozen.json", report)


def load(out, device):
    models = []
    for seed in SEEDS:
        info = read(out / str(seed) / "frozen.json")
        for mode in MODES:
            path = out / str(seed) / (mode + ".pt")
            if sha(path) != info[mode]["sha"]:
                raise ValueError("Changed weights")
            d = torch.load(path, weights_only=True, map_location=device)
            net = Joint(mode).to(device)
            net.load_state_dict(d["state"])
            models.append((mode, net.eval(), d["mu"], d["std"], d["t"]))
    return models


def actions(p, k, cost=1.):
    """Exact K semantic edits. A semantic adoption must also accept the text."""
    pc, ph = p[:, 0], p[:, 1]
    if (not 0 <= k <= len(p) or not np.isfinite(p).all() or (p < 0).any()
            or not np.allclose(p.sum(1), 1., atol=1e-5) or cost < 0):
        raise ValueError("Invalid budget or posterior")
    gain = pc - ph - cost * np.maximum(1. - 2 * pc, 0.)
    edit = np.zeros(len(p), dtype=bool)
    edit[np.argsort(-gain, kind="stable")[:k]] = True
    return edit, (pc >= .5) | edit


@torch.inference_mode()
def predict(out, profile, device):
    models = load(out, device)
    dest = out / profile
    dest.mkdir()
    rows = read(R5 / profile / "inputs.json")
    if profile == "source":
        rows = [r for r in rows if split(r) == "validation"]
    ids = [r["image_id"] for r in rows]
    if len(ids) != len(set(ids)) or len(ids) != dict(source=90, dense=100, sparse=100, wild=400)[profile]:
        raise ValueError("Wrong evaluation set")
    hashes = {}
    for key in ids:
        d = evidence(profile, key)
        x = torch.tensor(d["x"][:, SEM + TXT], device=device, dtype=torch.float32)
        probs = {m: [] for m in MODES}
        for mode, net, mu, std, temp in models:
            probs[mode].append((net((x - mu) / std) / temp).softmax(1))
        k = int((d["limited"].ravel()[d["flat"]] == d["proposal"]).sum())
        data = {}
        for mode, values in probs.items():
            p = torch.stack(values).mean(0).cpu().numpy()
            data[mode] = p
            data[mode + "_edit"], data[mode + "_mask"] = actions(p, k)
        data["uncoupled_edit"], data["uncoupled_mask"] = actions(data["bilinear"], k, 0.)
        path = dest / (key + ".npz")
        np.savez_compressed(path, **data)
        hashes[key] = sha(path)
    save(dest / "complete.json", dict(ids=ids, hashes=hashes, fit=sha(out / "protocol.json"),
                                      code=sha(Path(__file__))))
    print(profile, len(ids), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "train", "predict"])
    parser.add_argument("--out", type=Path, default=ROOT / "runs/round6/joint")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--profile", choices=["source", "dense", "sparse", "wild"])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    if args.stage == "prepare":
        make_data(args.out)
    elif args.stage == "train":
        train(args.out, args.seed, args.device)
    else:
        predict(args.out, args.profile, args.device)
