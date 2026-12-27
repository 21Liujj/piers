"""SynPASS, 80 historical routes. Run infer first, then score in a new process."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import re

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from PIL import Image

from round7_syn import ROOT, digest as sha, read, save
from study_controls import erp_cells

SYN = ROOT / "runs/round8/seam"
OUT = ROOT / "runs/round9/i2"
ARMS = ("flat", "fresh")
STEP = 576


def quotas(arm, frame):
    """Order is oldest to newest. Give the integer remainder to newer blocks."""
    if arm not in ARMS or not 1 <= frame <= 8:
        raise ValueError((arm, frame))
    extra = int(arm == "fresh" and frame > 1)
    q, r = divmod(STEP, frame + extra)
    seats = [q] * (frame + extra - r) + [q + 1] * r
    if extra:
        newest = seats.pop()
        seats[-1] += newest
    if sum(seats) != STEP or min(seats) < 64:
        raise ValueError("Invalid schedule")
    return seats


def inputs():
    """Ignore R8 decisions and their scores. Stratify from canonical RGB only."""
    manifest = read(SYN / "decisions.json")
    if manifest["protocol"] != sha(SYN / "protocol.json"):
        raise ValueError("R8 source manifest changed")
    rows = [{k: r[k] for k in ("image", "route", "rgb", "checkpoint")}
            for r in manifest["records"]]
    if (len(rows) != 80 or len({r["checkpoint"] for r in rows}) != 1 or
            any(len({r[k] for r in rows}) != 80 for k in ("image", "route", "rgb"))):
        raise ValueError("Expected one image per route, one checkpoint")
    for row in rows:
        key = row["image"]
        if not re.fullmatch(r"[\w-]+", key):
            raise ValueError(key)
        src = SYN / "images" / (key + ".png")
        if sha(src) != row["rgb"]:
            raise ValueError("RGB changed")
        with Image.open(src) as im:
            x = np.asarray(im.convert("RGB"), dtype=np.int16)
        if x.shape != (400, 2048, 3):
            raise ValueError("Unexpected canonical size")
        row["gradient"] = float(np.abs(x - np.roll(x, 1, axis=1)).mean())
    order = sorted(rows, key=lambda r: (-r["gradient"], r["image"]))
    for i, row in enumerate(order):
        row["texture"] = "high" if i < 40 else "low"
    return rows


def trace_summary(indices, arm):
    """Reconstruct both kinds of redundancy from the actual ordered indices."""
    if indices.shape != (16, STEP) or indices.min() < 0 or indices.max() >= 4096:
        raise ValueError("Invalid history trace")
    overlap, reread, plans = [], [], []
    seen = set()
    for slot, idx in enumerate(indices.astype(np.int64)):
        plan = quotas(arm, 1 + slot % 8)
        plans.append(plan)
        cells, repeated = [], 0
        for prev, local in enumerate(np.split(idx, np.cumsum(plan)[:-1])):
            if np.any(np.diff(local) <= 0):
                raise ValueError("Unsorted or repeated index within one block")
            cells.extend(erp_cells(local, prev, slot >= 8))
            keys = set((slot // 8 * 8 + prev) * 4096 + local)
            repeated += len(keys & seen)
            seen.update(keys)
        overlap.append(len(cells) - len(set(cells)))
        reread.append(repeated)
    return dict(quotas=plans, duplicate_cells=overlap, repeated_indices=reread,
                distinct_indices=len(seen))


class ScheduledReads:
    def __init__(self, engine):
        self.torch = engine.torch
        self.bank = engine.model.memory_bank
        r = self.bank.sparse_retriever
        self.original = r.retrieve
        r.retrieve = self.retrieve
        self.bank.sam_model.memory_attention.register_forward_pre_hook(self.observe, with_kwargs=True)
        engine.model.register_forward_hook(self.forward)

    def reset(self, arm):
        self.arm = arm
        self.pending, self.lengths, self.calls, self.indices = [], [], [], []
        self.failure = None
        self.history = {}

    def forward(self, module, args, outputs):
        self.calls.append(int(args[0]))

    def retrieve(self, **kw):
        # MemoryBank catches selection errors. Force an abort at attention entry.
        try:
            return self.select(kw)
        except Exception as e:
            self.failure = repr(e)
            raise

    def select(self, kw):
        torch = self.torch
        f, t = map(int, re.search(r"_f(\d+)_p(\d+)_", kw["memory_id"]).groups())
        prev = f - (self.bank.num_maskmem - t)
        slot = len(self.lengths)
        x, p, u = kw["memory_tokens"], kw["pos_tokens"], kw["uncertainty_map"]
        if (slot >= 16 or f != slot % 8 + 1 or prev != len(self.pending)
                or len(self.calls) != slot // 8 * 9 + f or tuple(kw["spatial_shape"]) != (64, 64)
                or x.shape[:2] != (4096, 1) or p.shape != x.shape or u.shape != (4096,)
                or kw["mode"] != "class_aware" or kw["rare_reserve_ratio"] != 0.15
                or kw["cache_enabled"] or kw["target_tokens"] is not None):
            raise ValueError(f"Unexpected history or selector at {kw['memory_id']}")
        quota = quotas(self.arm, f)[prev]
        kw["target_tokens"] = quota
        if self.arm == "fresh":
            # Priorities within each original class-protection stage, in order:
            # new ERP cell this step, unread source index, higher entropy.
            key = (slot // 8, prev)
            if prev == 0:
                self.covered = torch.zeros(64 * 256, device=x.device, dtype=torch.bool)
            if key not in self.history:
                self.history[key] = torch.zeros(4096, device=x.device, dtype=torch.bool)
            cells = erp_cells(torch.arange(4096, device=x.device), prev, slot >= 8)
            penalty = 2 * self.covered[cells].float() + self.history[key].float()
            score = u.float()
            kw["uncertainty_map"] = score - penalty * (score.max() - score.min() + 1)
        feats, pos, idx, stats = self.original(**kw)
        if (stats.fallback_used or stats.mask_shape_mismatch or stats.cache_hit
                or stats.selection_mode != "class_aware" or len(idx) != quota):
            raise ValueError("Unexpected retrieval")
        if self.arm == "fresh":
            self.covered[cells[idx]] = True
            self.history[key][idx] = True
        # Independently gather both features and the current temporal positions.
        self.pending.append((x.index_select(0, idx), p.index_select(0, idx), idx))
        return feats, pos, idx, stats

    def observe(self, module, args, kw):
        if self.failure:
            raise RuntimeError(self.failure)
        slot = len(self.lengths)
        if slot >= 16 or len(self.pending) != slot % 8 + 1:
            raise ValueError("Wrong attention history")
        for i, name in enumerate(("memory", "memory_pos")):
            actual = kw[name]
            expected = self.torch.cat([v[i] for v in self.pending], 0)
            if (actual.shape[0] != STEP or actual.dtype != expected.dtype
                    or not self.torch.equal(actual, expected) or not self.torch.isfinite(actual).all()):
                raise ValueError(f"Attention {name} differs at step {slot}")
        self.lengths.append(int(kw["memory"].shape[0]))
        self.indices.append(self.torch.cat([v[2] for v in self.pending]))
        self.pending.clear()

    def audit(self, report):
        m = report["memory_audit"]
        if (self.failure or self.pending or self.lengths != [STEP] * 16 or sum(self.lengths) != 9216
                or self.calls != list(range(9)) * 2 or m["fallbacks"] or m["calls"] != 72
                or m["max_tokens"] != STEP or report["weights_updated"] or report["ground_truth_reads"]
                or report["forward_calls"] != 18 or report["I3_budget"] != 0):
            raise ValueError((self.failure, self.lengths, self.calls, m))
        idx = self.torch.stack(self.indices).cpu().numpy()
        trace = trace_summary(idx, self.arm)
        trace.update(tokens=self.lengths, total=sum(self.lengths), peak=max(self.lengths),
                     verified_features_and_positions=True, forwards=self.calls)
        return trace, idx.astype(np.uint16)


def worker(job):
    from study_inference import SemanticEngine
    rows, arms, out = job
    os.environ.setdefault("PIERS_WEIGHTS_ROOT", str(ROOT.parent / "weights"))
    engine = SemanticEngine(ROOT, "i2", 0, dict(mode="class_aware", budget=STEP, keep_ratio=STEP/32768))
    trace = ScheduledReads(engine)
    records = []
    for i, row in enumerate(rows):
        key = row["image"]
        src = SYN / "images" / (key + ".png")
        if sha(src) != row["rgb"] or row["checkpoint"] != engine.checkpoint_sha256:
            raise ValueError("Image or checkpoint mismatch")
        for arm in arms:
            trace.reset(arm)
            prob, _, audit = engine.predict(src, project_on_device=True)
            evidence, idx = trace.audit(audit)
            if prob.shape != (13, 400, 2048) or not np.isfinite(prob).all():
                raise ValueError("Invalid prediction")
            path = out / arm / (key + ".npz")
            with path.open("xb") as f:
                np.savez_compressed(f, base=prob.argmax(0).astype(np.uint8), indices=idx)
            audit.update(image=key, arm=arm, rgb=row["rgb"], sha=sha(path), trace=evidence)
            save(path.with_suffix(".json"), audit)
            records.append(dict(image=key, arm=arm, audit=sha(path.with_suffix(".json"))))
        if i % 5 == 0:
            print("complete", key, i + 1, "/", len(rows), flush=True)
    return records


def infer(args):
    rows = inputs()
    if args.limit:
        rows = rows[:args.limit]
    out, arms = args.out, args.arms
    n = min(args.workers, len(rows))
    out.mkdir(parents=True, exist_ok=False)
    for arm in arms:
        (out / arm).mkdir()
    save(out / "protocol.json", dict(
        code=sha(Path(__file__)), engine=sha(ROOT / "scripts/piers/full_model_semantic.py"),
        controls=sha(Path(__file__).with_name("study_controls.py")), decisions=sha(SYN / "decisions.json"),
        rows=rows, workers=n, arms=arms, steps=16, tokens=9216, peak=STEP, forwards=18,
        quotas={a: [quotas(a, f) for f in range(1, 9)] * 2 for a in arms},
        allocation="Flat equal shares. Fresh doubles newest weight, prioritizes cells unseen within "
                   "step then indices unread from same directional block, then entropy. 15% class protection.",
        primary=f"{arms[0]} minus R8 class_aware 1024, full-cohort 13-class mIoU in percentage points",
        secondary="All other contrasts incl dense. High/low horizontal RGB gradient, top 40 of 80 by "
                  "mean absolute circular horizontal RGB difference, tie by image ID. Fixed groups.",
        seed=1234, bootstrap=10000, unit="route", pilot=len(rows) != 80))
    with ProcessPoolExecutor(max_workers=n) as pool:
        records = sum(pool.map(worker, [(rows[i::n], arms, out) for i in range(n)]), [])
    if len(records) != len(rows) * len(arms):
        raise ValueError("Incomplete inference")
    save(out / "frozen.json", dict(protocol=sha(out / "protocol.json"), records=records))
    print("Frozen", len(records), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("infer", "score"))
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--limit", type=int, default=0, help="Smoke test only, full scoring requires 80")
    args = p.parse_args()
    if args.workers < 1 or not 0 <= args.limit <= 80 or len(set(args.arms)) != len(args.arms):
        p.error("Check --workers, --limit and --arms")
    if args.stage == "infer":
        infer(args)
    else:
        from round9_i2_score import score
        score(args.out)
