"""Supervised DensePASS cross-fitting. Separate from the training-free R9 results.

Run round9_i1.py predict and score first. Then run this script with train,
predict and score, in that order. Only train and score open DensePASS labels.
"""
import argparse
import hashlib
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn
import round9_i1 as r9
from round9_i1 import PROFILES, SRC, ROOT, read, save, sha

OUT = ROOT / "runs/round9/i1_fit"
MODES = ("semantic", "limited_head", "joint")
RULES = ("map", "free", "strict", "support")
NAMES = tuple(m+"_"+r for m in MODES for r in RULES)
CFG = dict(folds=5, seed=1234, samples=32768, batch=4096, steps=2048, lr=.002,
           weight_decay=.001, scales=[0, 4, 16, 64], prior=4., channels=[248, 96, 64, 13],
           support_radius=128, train_profile="dense")


def folds(ids):
    # Same assignment as R7. Each panorama is a single unit across all profiles.
    order = sorted(ids, key=lambda k: hashlib.sha256(("r7/" + k).encode()).hexdigest())
    return {key: j % CFG["folds"] for j, key in enumerate(order)}


def inputs(ref):
    frozen = read(ref / "frozen.json")
    protocol = read(ref / "protocol.json")
    ids = protocol["ids"]
    if (len(ids) != 100 or len(set(ids)) != 100 or frozen["protocol"] != sha(ref/"protocol.json")
            or protocol["code"] != sha(Path(r9.__file__)) or protocol["config"] != r9.CFG
            or ids != read(SRC / "protocol.json")["ids"]):
        raise ValueError("Changed training-free inputs")
    hashes = {}
    for p in PROFILES:
        if [r["key"] for r in frozen["records"][p]] != ids:
            raise ValueError("Profile order mismatch")
        for r in frozen["records"][p]:
            key = r["key"]
            meta = read(SRC / p / (key + ".json"))
            if (meta["output_sha256"] != r["source"] or
                    hashes.setdefault(key, meta["image_sha256"]) != meta["image_sha256"]):
                raise ValueError("Mismatched panorama identity")
    if len(set(hashes.values())) != len(ids):
        raise ValueError("Duplicate panorama across IDs")
    return ids, hashes, frozen["records"]


def image(profile, rec):
    path = SRC / profile / (rec["key"] + ".npz")
    if sha(path) != rec["source"]:
        raise ValueError("Changed R3 output")
    with np.load(path, allow_pickle=False) as f:
        base, before, limited = (f[z] for z in ("base", "before", "limited"))
        bounded, guided = (np.unpackbits(f[z], axis=2, count=2048) for z in ("bounded", "guided"))
    return base, before, limited, bounded, guided


def features(data, device, idx=None):
    """Shared 4-scale class occupancy. Prefix sums use exact integer arithmetic.

    The x axis is periodic, and vertical windows are truncated at the two edges.
    Channel layout per scale is 13 base, 13 before, 13 limited, 11 bounded, 11 guided.
    """
    base, before, limited, bounded, guided = data
    h, w = base.shape
    labels = torch.as_tensor(np.stack([base, before, limited]), device=device)
    maps = (labels[:, :, :, None] == torch.arange(13, device=device))
    maps = maps.permute(1, 2, 0, 3).reshape(h, w, 39)
    text = torch.as_tensor(np.concatenate([bounded, guided]), device=device).permute(1, 2, 0)
    x = torch.cat([maps.to(torch.uint8), text], dim=2)
    # Map 0 and 1 to the centers of the top and bottom rows.
    y = torch.linspace(-1., 1., h, device=device)
    pos = torch.stack([y, y.abs(), y.square(), torch.ones_like(y)], 1)
    pos = pos[:, None, :].expand(h, w, 4)
    if idx is not None:
        idx = torch.as_tensor(idx, device=device, dtype=torch.long)
        rows, cols = idx // w, idx % w

    def take(a):
        return (a if idx is None else a[rows, cols]).reshape(-1, a.shape[-1]).half()

    columns = [take(x)]
    pad = max(CFG["scales"])
    padded = torch.cat([x[:, -pad:], x, x[:, :pad]], dim=1)
    integral = torch.zeros((h+1, w+2*pad+1, 61), dtype=torch.int32, device=device)
    integral[1:, 1:] = torch.cumsum(torch.cumsum(padded, 1, dtype=torch.int32), 0, dtype=torch.int32)
    row = torch.arange(h, device=device)
    for r in CFG["scales"][1:]:
        lo, hi = (row-r).clamp_min(0), (row+r+1).clamp_max(h)
        denominator = ((hi-lo) * (2*r+1)).float()
        if idx is None:
            left, right = pad-r, pad+r+1
            across = integral[:, right:right+w] - integral[:, left:left+w]
            total = across.index_select(0, hi) - across.index_select(0, lo)
            z = total.float() / denominator[:, None, None]
            columns.append(z.reshape(-1, 61).half())
            del across, total, z
        else:
            a, b, l, u = lo[rows], hi[rows], cols+pad-r, cols+pad+r+1
            total = integral[b, u] - integral[b, l] - integral[a, u] + integral[a, l]
            columns.append((total.float() / denominator[rows, None]).half())
    return torch.cat([*columns, take(pos)], dim=1)


class Head(nn.Module):
    """Same parameter count for all modes. Withheld channels are zero throughout."""
    def __init__(self, mode):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(248, 96), nn.SiLU(), nn.Linear(96, 64),
                                 nn.SiLU(), nn.Linear(64, 13))
        mask = torch.ones(248)
        width = dict(semantic=26, limited_head=39, joint=61)[mode]
        for i in range(4):
            mask[i*61+width:(i+1)*61] = 0
        self.register_buffer("use", mask, persistent=False)

    def forward(self, x):
        return self.net(x * self.use) + CFG["prior"] * x[:, :13]


def fit(x, y, mode, device, seed):
    torch.manual_seed(seed)
    net = Head(mode).to(device)
    train_rng = torch.Generator(device=device).manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    for _ in range(CFG["steps"]):
        ix = torch.randint(len(y), (CFG["batch"],), device=device, generator=train_rng)
        loss = nn.functional.cross_entropy(net(x.index_select(0, ix).float()), y.index_select(0, ix))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite loss")
    return net, float(loss.detach())


def train(out, ref, device):
    from round6_joint_score import ground, label
    ids, hashes, records = inputs(ref)
    group = folds(ids)
    out.mkdir(exist_ok=False, parents=True)
    save(out / "protocol.json", dict(config=CFG, ids=ids, folds=group, images=hashes,
         code=sha(Path(__file__)), reference=sha(ref / "frozen.json"), torch=str(torch.__version__),
         numpy=np.__version__, modes=MODES, rules=RULES,
         scope="DensePASS target supervision. Each model excludes all versions of its 20 holdouts.",
         primary="joint_support vs semantic_support and limited_head_support, all pixels, sparse mask11",
         secondary="unrestricted, MAP, strict and training-free controls, dense replay",
         support="class-specific dilation radius 128 OR same-class semantic component with a seed",
         utility="first-order pooled IoU gain using base training confusion, fixed 11 queries",
         warning="Paired image intervals conditional on fitted folds. No refitting inside bootstrap."))
    p = CFG["train_profile"]
    truth = ground(p)
    if set(truth) != set(ids):
        raise ValueError("Wrong training data")
    # Extract each image independently. There is no shared normalization or
    # cross-image operation until the held-out fold has been left out.
    samples = {}
    for i, rec in enumerate(records[p]):
        key = rec["key"]
        data = image(p, rec)
        gt = label(p, truth[key]).ravel()
        base = data[0].ravel()
        valid = gt != 255
        h = np.bincount(13*gt[valid].astype(int)+base[valid], minlength=169).reshape(13, 13)
        idx = np.random.default_rng(CFG["seed"]+i).choice(len(gt), CFG["samples"], replace=False)
        idx = idx[valid[idx]]
        samples[key] = (features(data, device, idx), torch.as_tensor(gt[idx], device=device,
                        dtype=torch.long), h)
    print("Independent samples ready", len(samples), flush=True)
    models = {}
    for fold in range(5):
        train_ids = [k for k in ids if group[k] != fold]
        holdout = [k for k in ids if group[k] == fold]
        if (len(train_ids) != 80 or len(holdout) != 20 or
                set(hashes[k] for k in train_ids) & set(hashes[k] for k in holdout)):
            raise ValueError("Cross-fold leakage")
        xx, yy, hh = zip(*(samples[k] for k in train_ids))
        x, y, hist = torch.cat(xx), torch.cat(yy), np.sum(hh, axis=0)
        model = dict(train=train_ids, holdout=holdout, hist=hist.tolist(), states={}, samples=len(y))
        for mode in MODES:
            net, last = fit(x, y, mode, device, CFG["seed"]+fold)
            model["states"][mode] = net.cpu().state_dict()
            print("fold", fold, mode, len(y), "last CE", round(last, 5), flush=True)
        path = out / f"fold{fold}.pt"
        torch.save(model, path)
        models[str(fold)] = dict(sha=sha(path), train=train_ids, holdout=holdout,
                                 samples=len(y), base_hist=hist.tolist())
        del x, y
    save(out / "models.json", dict(protocol=sha(out/"protocol.json"), folds=models,
         labels={key: truth[key]["GT_sha256"] for key in ids}))


def verify(out, ref):
    ids, hashes, records = inputs(ref)
    cfg, models = read(out / "protocol.json"), read(out / "models.json")
    if (cfg["code"] != sha(Path(__file__)) or cfg["reference"] != sha(ref / "frozen.json")
            or cfg["config"] != CFG or cfg["images"] != hashes or cfg["folds"] != folds(ids)
            or cfg["ids"] != ids or models["protocol"] != sha(out / "protocol.json")):
        raise ValueError("Protocol changed")
    for fold, info in models["folds"].items():
        if (info["train"] != [k for k in ids if cfg["folds"][k] != int(fold)]
                or info["holdout"] != [k for k in ids if cfg["folds"][k] == int(fold)]
                or sha(out / f"fold{fold}.pt") != info["sha"]):
            raise ValueError("Invalid training fold")
    return cfg, models, records


def decisions(net, x, support, strict, hist):
    """One label per pixel, plus the option to return none of the 11 queries.

    Given training IoU J and union U for a class, the expected first variation
    for adding the pixel is [p - (1-p) J] / U. This is a fixed approximation,
    not an exact optimizer of the test IoU. MAP is a separately scored control.
    """
    t = hist.diagonal()[:11]
    u = (hist.sum(0)[:11] + hist.sum(1)[:11] - t).clamp_min(1.)
    j = t/u
    chunks = {r: [] for r in RULES}
    for offset in range(0, len(x), 65536):
        s = slice(offset, offset+65536)
        p = net(x[s].float()).softmax(1)
        chosen = p.argmax(1)
        chunks["map"].append(chosen.masked_fill(chosen >= 11, 255).byte())
        q = p[:, :11]
        gain = (q - (1-q)*j)/u
        for name, allowed in [("free", None), ("strict", strict), ("support", support)]:
            scores = gain if allowed is None else gain.masked_fill(~allowed[s], -1)
            value, c = scores.max(1)
            chunks[name].append(c.masked_fill(value <= 0, 255).byte())
    return {r: torch.cat(z).cpu().numpy().reshape(400, 2048) for r, z in chunks.items()}


@torch.inference_mode()
def predict(out, ref, device):
    import cv2
    cv2.setNumThreads(1)
    cfg, models, records = verify(out, ref)
    trained = {}
    for f, info in models["folds"].items():
        checkpoint = torch.load(out / f"fold{f}.pt", map_location="cpu", weights_only=True)
        if (checkpoint["train"] != info["train"] or checkpoint["holdout"] != info["holdout"]
                or checkpoint["hist"] != info["base_hist"]):
            raise ValueError("Training checkpoint mismatch")
        nets = {}
        for mode in MODES:
            net = Head(mode)
            net.load_state_dict(checkpoint["states"][mode])
            nets[mode] = net.to(device).eval()
        trained[int(f)] = nets, torch.tensor(checkpoint["hist"], dtype=torch.float32, device=device)
    manifest = {}
    for profile in PROFILES:
        folder = out / profile
        folder.mkdir()
        manifest[profile] = {}
        for i, rec in enumerate(records[profile]):
            key = rec["key"]
            fold = cfg["folds"][key]
            if key in models["folds"][str(fold)]["train"]:
                raise ValueError("Held-out image included in training")
            nets, hist = trained[fold]
            data = image(profile, rec)
            path = ref / profile / (key + ".npz")
            if sha(path) != rec["sha"]:
                raise ValueError("Changed reference predictions")
            mask = data[3].astype(bool)
            with np.load(path) as z:
                regions = np.unpackbits(z["seeded"], axis=2, count=2048).astype(bool)
            for c, m in enumerate(mask):
                regions[c] |= r9.window(m, CFG["support_radius"], expand=True)

            def flat(m):
                return torch.as_tensor(m.reshape(11, -1).T.copy(), device=device)
            support, strict = flat(regions), flat(mask)
            x = features(data, device)
            outputs = {}
            for mode, net in nets.items():
                for rule, pred in decisions(net, x, support, strict, hist).items():
                    if rule in ("strict", "support"):
                        allowed = mask if rule == "strict" else regions
                        y, col = np.where(pred < 11)
                        if not allowed[pred[y, col], y, col].all():
                            raise ValueError("Support violation")
                    outputs[mode+"_"+rule] = pred
            del x
            dst = folder / path.name
            with dst.open("xb") as f:
                np.savez_compressed(f, **outputs)
            manifest[profile][key] = dict(sha=sha(dst), fold=fold)
            if (i+1) % 25 == 0:
                print("predicted", profile, i+1, flush=True)
    save(out / "frozen.json", dict(models=sha(out / "models.json"), records=manifest))


def measure(y, prior, outputs):
    """Region × TP/FP/FN × class for each exclusive prediction map."""
    region = prior.sum(0, dtype=np.uint8).clip(max=2)
    ok = y != 255
    valid = np.bincount(region[ok], minlength=3)
    def count(mask, label):
        return np.bincount(region[mask]*11 + label[mask], minlength=33).reshape(3, 11)
    actual = count(y < 11, y)
    items = []
    for name in NAMES:
        pred = outputs[name]
        tp = count((pred == y) & (pred < 11), pred)
        area = count((pred < 11) & ok, pred)
        a = np.stack([tp, area-tp, actual-tp], axis=1)
        items.append(np.concatenate([a.sum(0, keepdims=True), a]))
    return np.stack(items), np.r_[valid.sum(), valid]


def score(out, ref):
    from round6_joint_score import ground, label
    cfg, models, records = verify(out, ref)
    frozen = read(out / "frozen.json")
    if frozen["models"] != sha(out / "models.json"):
        raise ValueError("Changed models")
    for profile in PROFILES:
        ids = cfg["ids"]
        truth = ground(profile)
        if (set(ids) != set(truth) or list(frozen["records"][profile]) != ids
                or models["labels"] != {k: truth[k]["GT_sha256"] for k in ids}):
            raise ValueError("Changed evaluation labels or IDs")
        summed, valid = [], []
        for rec in records[profile]:
            key = rec["key"]
            item = frozen["records"][profile][key]
            path = out / profile / (key + ".npz")
            if item["fold"] != cfg["folds"][key] or sha(path) != item["sha"]:
                raise ValueError("Changed prediction")
            gt = label(profile, truth[key])
            with np.load(path) as f:
                a, v = measure(gt, image(profile, rec)[3], f)
            summed.append(a)
            valid.append(v)
        valid = np.stack(valid)
        reference = ref / profile / "score"
        other = read(reference / "metrics.json")
        if (other["frozen"] != cfg["reference"] or
                other["counts"] != sha(reference/"per_image.npz")):
            raise ValueError("Changed reference counts")
        with np.load(reference / "per_image.npz") as d:
            if (d["ids"].tolist() != ids or not np.array_equal(d["valid_pixels"], valid)
                    or d["strata"].tolist() != list(r9.STRATA)):
                raise ValueError("Unmatched regions")
            all_counts = np.concatenate([np.stack(summed), d["tp_fp_fn"]], axis=1)
            names = [*NAMES, *d["arms"].tolist()]
        positives = all_counts[:, :, :, 0] + all_counts[:, :, :, 2]
        if not (positives == positives[:, :1]).all():
            raise ValueError("Unmatched class counts")
        dst = out / profile / "score"
        dst.mkdir()
        np.savez_compressed(dst / "per_image.npz", ids=ids, arms=names, strata=r9.STRATA,
            tp_fp_fn=all_counts, valid_pixels=valid, folds=[cfg["folds"][k] for k in ids])
        report = r9.summarize(all_counts, valid, names, "joint_support")
        # The unrestricted and strict controls compare like with like.
        for rule in ("map", "free", "strict"):
            selected = [m+"_"+rule for m in MODES]
            comp = r9.summarize(all_counts[:, [names.index(n) for n in selected]],
                                valid, selected, "joint_"+rule)
            for region in r9.STRATA:
                report["strata"][region]["contrasts"].update(comp["strata"][region]["contrasts"])
        report.update(profile=profile, code=sha(Path(__file__)), counts=sha(dst / "per_image.npz"),
                      frozen=sha(out / "frozen.json"), scope=cfg["scope"], warning=cfg["warning"])
        save(dst / "metrics.json", report)
        section = report["strata"]["all"]
        print(profile, {n: round(v["mask11"], 4) for n, v in section["arms"].items()}, flush=True)
        for control in ("semantic_support", "limited_head_support", "projection_limited"):
            print("joint_support minus", control,
                  section["contrasts"]["joint_support-"+control]["mask11"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "predict", "score"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--reference", type=Path, default=r9.OUT)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    if args.stage == "score":
        score(args.out, args.reference)
    else:
        (train if args.stage == "train" else predict)(args.out, args.reference, args.device)
