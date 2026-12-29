"""R50. Fixed-window memory interventions with shared image encodings and independent histories."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import time
from types import FunctionType, SimpleNamespace

import numpy as np
from PIL import Image

import round48_49_infer as api
import round48_49_predict as base
from round11_active import ROOT, digest, read, require
from round13_timing import compute_pids
from round44_joint import fingerprint
from round48_49_predict import write

PUBLIC = ROOT / "results/round50/i2"
OUT = ROOT / "runs/round50/i2"
SPEC = PUBLIC / "protocol.json"
LOCK = PUBLIC / "predictions.json"
DESIGN = PUBLIC / "design.json"
ARMS = ["ca128", "all4096", "top128", "top512", "tile128", "tile512", "grid128", "ca512", "packed128"]
BUDGET = {arm: int(re.search(r"\d+", arm)[0]) for arm in ARMS}
FIELDS = ["cells", "rare", "mean_entropy", "selected_entropy", "rare_pool", "top_overlap", "effective_cells"]


def inputs():
    dense = [dict(key=r["key"], part="dense", rgb=r["rgb"], head=r["head"])
             for r in read(base.HISTORY)["inputs"] if r["part"] == "dense"]
    cvrg = [dict(key=k, part="cvrg", rgb=h, head=5) for k, h in read(base.SPEC)["inputs"].items()]
    require(len(dense) == 100 and len(cvrg) == 76, "Sample sizes")
    heads = read(api.oof.MODEL)["heads"]
    for row in dense + cvrg:
        fit = heads[row["head"]]
        require(row["key"] not in fit["train"] and
                (row["part"] == "cvrg" or row["key"] in fit["evaluation"]), "Head leakage")
    return dense + cvrg


def reference():
    refs = read(api.cost.ONLINE)["records"].copy()
    refs.update({k: rec["sha"] for k, rec in read(base.LOCK)["records"].items()})
    return refs


def read_rgb(row):
    key = row["key"]
    file = (base.DATA / Path(key).name if row["part"] == "cvrg" else
            ROOT.parent / "data/DensePASS/leftImg8bit/val" / (key.split("_")[-1] + "_.png"))
    require(digest(file) == row["rgb"], "Changed RGB " + key)
    with Image.open(file) as im:
        rgb = np.array(im.convert("RGB"))
    return api.canonical(rgb) if row["part"] == "cvrg" else rgb


class Probe:
    def __init__(self):
        self.model, self.text = api.make("s12")
        m = self.model
        self.t = m.t
        self.encoder = m.model.encoder.forward
        m.model.encoder.forward = self.shared
        self.original = m.bank.sparse_retriever._class_aware_selection
        m.bank.sparse_retriever._class_aware_selection = self.select
        m.retrieval = self.retrieve
        self.original_rotation = m.rotate_selected
        m.rotate_selected = self.rotate
        # Private function globals allow only the expected token trace to vary with K.
        f = api.cost.visual_scores
        scope = dict(f.__globals__, visual=SimpleNamespace(trace=self.trace))
        self.visual = FunctionType(f.__code__, scope, f.__name__, f.__defaults__, f.__closure__)

    def trace(self, arm):
        require(arm == "s12", "Not the circular probe")
        return [self.k, self.k * 2] * 4

    def shared(self, x):
        # FPN lists are modified by the model. Copy tensor leaves, and check identical window bytes.
        def copy(v):
            if isinstance(v, dict):
                return {k: copy(item) for k, item in v.items()}
            if isinstance(v, (tuple, list)):
                return type(v)(copy(item) for item in v)
            return v.clone() if self.t.is_tensor(v) else v

        if self.index == len(self.windows):
            self.windows.append((x.clone(), self.encoder(x)))
        old, value = self.windows[self.index]
        require(self.t.equal(old, x), "Encoder input drift")
        self.index += 1
        return copy(value)

    def rotate(self, torch, original, q, k, freqs, idx):
        if self.arm == "packed128":
            idx = torch.arange(idx.numel(), device=idx.device) % self.k
        return self.original_rotation(torch, original, q, k, freqs, idx)

    def select(self, memory_tokens, rare_class_mask_hw, quota, rare_reserve_ratio=.15, base_score=None):
        t = self.t
        require(quota == self.k and len(memory_tokens) == 4096 and base_score.shape == (4096,)
                and rare_class_mask_hw.numel() == 4096 and rare_reserve_ratio == .15, "Invalid selection data")
        mask = rare_class_mask_hw.reshape(-1) > 0
        score = base_score.float()
        if self.arm.startswith(("tile", "grid")):
            h, w = (8, 4) if self.k == 128 else (4, 2)
            indices = t.arange(4096, device=score.device).reshape(64 // h, h, 64 // w, w)
            tiles = indices.permute(0, 2, 1, 3).reshape(self.k, h * w)
            if self.arm == "grid128":
                idx = tiles[:, self.phase]
            else:
                idx = tiles.gather(1, score[tiles].argmax(1, keepdim=True)).flatten()
            idx = idx.sort().values
        elif self.arm == "all4096":
            idx = t.arange(4096, device=score.device)
        else:
            ratio = 0. if self.arm.startswith("top") else rare_reserve_ratio
            idx, mismatch = self.original(memory_tokens, rare_class_mask_hw, quota, ratio, base_score)
            require(not mismatch, "Retrieval mismatch")
        if not self.rechecking:
            self.chosen.append((idx, score, mask))
        return idx, False

    def retrieve(self, **kw):
        m = self.model
        frame, pos = map(int, re.search(r"_f(\d+)_p(\d+)_", kw["memory_id"]).groups())
        prev = frame - (m.bank.num_maskmem - pos)
        require(0 <= prev < frame <= 2 and kw["mode"] == "class_aware", "History order")
        kw["target_tokens"] = self.k
        if prev not in m.obj.cache:
            a, b, idx, stats = m.obj.original(**kw)
            require(len(idx) == self.k and not stats.fallback_used, "Retrieval error")
            m.obj.cache[prev] = (idx, stats)
            return a, b, idx, stats
        self.hits += 1
        idx, stats = m.obj.cache[prev]
        if self.arm == "ca128":
            # Diagnostic recomputation. The production call still uses the cached indices.
            self.rechecking = True
            fresh = m.obj.original(**kw)[2]
            self.rechecking = False
            require(self.t.equal(fresh, idx), "Reuse changed locations")
        return (kw["memory_tokens"].index_select(0, idx), kw["pos_tokens"].index_select(0, idx),
                idx, replace(stats, cache_hit=True, memory_id=kw["memory_id"]))

    def diagnostics(self):
        require(len(self.chosen) == 8 and self.hits == 4 and self.index == 12, "Wrong history accounting")
        idx, score, rare = [self.t.stack(v) for v in zip(*self.chosen)]
        loc = idx.cpu().numpy()
        require(loc.shape == (8, self.k) and (np.diff(loc, axis=1) > 0).all(), "Duplicate indices")
        count = np.stack([np.bincount(row // 512 * 8 + row % 64 // 8, minlength=64) for row in loc])
        top = self.t.zeros_like(rare).scatter_(1, score.topk(self.k, dim=1).indices, True)
        values = [(count > 0).sum(1), rare.gather(1, idx).sum(1).cpu().numpy(), score.mean(1).cpu().numpy(),
                  score.gather(1, idx).mean(1).cpu().numpy(), rare.sum(1).cpu().numpy(),
                  top.gather(1, idx).sum(1).cpu().numpy(), self.k ** 2 / (count ** 2).sum(1)]
        return np.array(values).mean(1).round(7).tolist()

    def run(self, row, ref, debug=False):
        rgb = read_rgb(row)
        key = row["key"]
        fit = read(api.oof.MODEL)["heads"][row["head"]]
        self.phase = sha256(("grid50/" + key).encode()).digest()[0] % 32
        self.windows = []
        out, hashes, stats = [], [], []
        with self.t.no_grad():
            word = self.text.encode(self.t, rgb)
            for arm in ARMS:
                self.arm, self.k = arm, BUDGET[arm]
                self.chosen, self.hits, self.index, self.rechecking = [], 0, 0, False
                scores = self.visual(self.model, rgb, "011")
                require(bool(self.t.isfinite(scores).all()), "Non-finite score")
                pred = api.corrected(api.cost.quantize(scores), word, fit)
                stats.append(self.diagnostics())
                pair = [fingerprint(m) for m in pred]
                if arm in ("ca128", "all4096"):
                    expected = ("011", "111") if arm == "ca128" else ("001", "101")
                    require(pair == [ref[a] for a in expected], f"Anchor drift: {key} {arm}")
                if debug:
                    print(key, arm, stats[-1][:2], "peak MiB", self.t.cuda.max_memory_reserved() >> 20, flush=True)
                out.append(np.stack(pred))
                hashes.append(pair)
        self.windows = []
        return np.stack(out), dict(sha=hashes, diagnostics=stats)


def protocol():
    require(base.protocol() == read(base.SPEC) and list(read(DESIGN)["arms"]) == ARMS, "Source drift")
    require(digest(base.LOCK) == "cf1a44460e7fab0f85d20f4c60f5069fbc85ca679024193143f845f34cbcf90c"
            and digest(api.cost.ONLINE) == "422d09a400d824dea4c8fd7061f7c032124e02d00eca3927e8fd7396ba28e1f2",
            "Reference prediction drift")
    core = ROOT / "third_party/effective_omnisam"
    files = [DESIGN, Path(__file__).resolve(), base.SPEC, base.LOCK, api.cost.ONLINE, base.HISTORY,
             api.oof.MODEL, core / "model/modules/sparse_memory_retriever.py", core / "model/memory_bank.py",
             core / "model/model.py", core / "sam/sam_lora_image_encoder.py",
             ROOT / "experiments/paper20261109/runtime/i1_runtime.py",
             ROOT / "scripts/paper/study_inference.py", base.PUBLIC / "paired.npz",
             api.cost.PUBLIC / "paired.npz", base.INTAKE / "audit.json"]
    return dict(files={p.relative_to(ROOT).as_posix(): digest(p) for p in files}, arms=ARMS, budgets=BUDGET,
                diagnostics=FIELDS, inputs=inputs(), checkpoint=api.cost.visual.CHECKPOINT, clip=api.cost.clip.WEIGHTS,
                settings=["raw", "text"], layout=api.cost.PLAN["geometry"]["circular"],
                ordering=api.cost.PLAN["geometry"]["group_order"])


def audit(spec, records):
    refs = reference()
    require(len(records) == 176 and list(records) == [row["key"] for row in spec["inputs"]], "Membership")
    for key, row in records.items():
        pair = row["sha"]
        require(len(pair) == len(ARMS) and all(len(x) == 2 and all(len(bytes.fromhex(h)) == 32 for h in x)
                                               for x in pair), "Malformed mask hashes")
        require(pair[:2] == [[refs[key][a] for a in ("011", "111")], [refs[key][a] for a in ("001", "101")]],
                "Source anchors changed: " + key)
        values = np.array(row["diagnostics"])
        require(values.shape == (len(ARMS), len(FIELDS)) and np.isfinite(values).all(), "Selection summary")
        for arm, (count, rare, total, selected, available, overlap, effective) in zip(ARMS, values, strict=True):
            k = BUDGET[arm]
            require(1 <= effective <= count <= 64 and 0 <= rare <= min(k, available) and available <= 4096
                    and 0 <= overlap <= k, "Budget accounting")
            if arm.startswith(("tile", "grid", "all")):
                require(count == effective == 64, "Missing spatial coverage")


def verify():
    spec = protocol()
    lock = read(LOCK)
    require(spec == read(SPEC) and lock["protocol"] == digest(SPEC), "Protocol drift")
    audit(spec, lock["records"])
    print("PASS R50 I2 lock", len(spec["inputs"]), "images,", 2 * len(ARMS), "masks/image")


def worker(tasks):
    probe = Probe()
    refs = reference()
    records = {}
    for row in tasks:
        key = row["key"]
        output, records[key] = probe.run(row, refs[key])
        with (OUT / (Path(key).stem + ".npz")).open("xb") as f:
            np.savez_compressed(f, pred=output)
    return records


def predict(workers):
    spec = protocol()
    require(not compute_pids() and 1 <= workers <= 16 and not OUT.exists() and not LOCK.exists(),
            "Existing run or GPU in use")
    if not SPEC.exists():
        write(SPEC, spec)
    require(read(SPEC) == spec, "Protocol mismatch")
    OUT.mkdir(parents=True)
    rows = spec["inputs"]
    print("FROZEN", digest(SPEC), workers, "workers", flush=True)
    start = time.monotonic()
    samples, merged = [], {}
    with ProcessPoolExecutor(workers) as pool:
        pending = {pool.submit(worker, rows[i::workers]) for i in range(workers)}
        while pending:
            done, pending = wait(pending, timeout=5)
            line = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                            "--format=csv,noheader,nounits"], text=True)
            gpu, mib = map(int, line.split(","))
            samples.append(dict(seconds=round(time.monotonic() - start, 2), gpu_percent=gpu,
                                used_mib=mib, completed=len(list(OUT.glob("*.npz")))))
            print("GPU", *samples[-1].values(), flush=True)
            for f in done:
                merged.update(f.result())
    records = {row["key"]: merged[row["key"]] for row in rows}
    require(protocol() == read(SPEC), "Inputs changed during run")
    audit(spec, records)
    write(LOCK, dict(protocol=digest(SPEC), records=records, workers=workers, samples=samples,
                     elapsed_s=round(time.monotonic() - start, 3)))
    verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "check", "predict", "verify"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.stage == "predict":
        predict(args.workers)
    elif args.stage == "verify":
        verify()
    elif args.stage == "smoke":
        probe = Probe()
        for row in inputs()[::100]:
            probe.run(row, reference()[row["key"]], debug=True)
    else:
        plan = protocol()
        for row in plan["inputs"]:
            read_rgb(row)
        print("PASS", len(plan["inputs"]), "RGB inputs")
