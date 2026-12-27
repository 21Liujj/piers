"""Bounded GPU study: reuse history indices and vary observation weight at fixed views."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import time

from study_inference import DENSE, ROOT, SemanticEngine, sha, Image, np
from study_controls import ReadTrace
from i1_pilot import read, save, verify

CONFIG = ROOT / "configs/piers/round2.json"


def spatial_indices(score, policy):
    import torch
    if score.numel() != 4096:
        raise ValueError("Expected a 64 by 64 memory grid")
    if policy == "grid":
        cells = torch.arange(128, device=score.device)
        return (cells // 16 * 8 + 4)*64 + (cells % 16 * 4 + 2)
    if policy not in ("stratified", "hybrid"):
        raise ValueError(f"Unknown spatial rule {policy}")
    width = 4 if policy == "stratified" else 8
    # One locally informative token per cell, then fill the remaining budget globally.
    blocks = score.reshape(8, 8, 64//width, width).permute(0, 2, 1, 3).reshape(-1, 8*width)
    pos = blocks.argmax(1)
    cell = torch.arange(len(pos), device=score.device)
    idx = (cell//(64//width)*8 + pos//width)*64 + cell%(64//width)*width + pos%width
    if len(idx) < 128:
        rest = score.flatten().clone()
        rest[idx] = -torch.inf
        idx = torch.cat((idx, rest.topk(128-len(idx)).indices))
    return idx.sort().values


class CachedRead:
    """Reuse only indices, never the time-dependent positional embedding."""
    def __init__(self, engine, policy):
        self.engine = engine
        self.policy = policy
        retriever = engine.model.memory_bank.sparse_retriever
        self.select = retriever.retrieve
        retriever.retrieve = self.retrieve
        self.trace = ReadTrace(engine, "round2")
        self.reset()

    def reset(self):
        self.trace.reset()
        self.cache = {}
        self.hits = 0

    def retrieve(self, **kw):
        m = re.search(r"_f(\d+)_p(\d+)_", kw["memory_id"])
        if not m or tuple(kw["spatial_shape"]) != (64,64):
            raise ValueError("Incompatible memory layout")
        f, t = map(int, m.groups())
        previous = f - (self.engine.model.memory_bank.num_maskmem - t)
        slot = len(self.trace.lengths)
        direction = int(8 <= slot < 16 or slot == 17)
        key = direction, previous
        if key not in self.cache:
            feats, pos, idx, stats = self.select(**kw)
            if self.policy != "reuse":
                idx = spatial_indices(kw["uncertainty_map"], self.policy)
                feats = kw["memory_tokens"].index_select(0, idx)
                pos = kw["pos_tokens"].index_select(0, idx)
            if len(idx) != 128 or not 0 <= previous < 9:
                raise ValueError("Unexpected local quota or history")
            self.cache[key] = idx, stats
            return feats, pos, idx, stats
        idx, stats = self.cache[key]
        self.hits += 1
        return (kw["memory_tokens"].index_select(0, idx), kw["pos_tokens"].index_select(0, idx),
                idx, replace(stats, cache_hit=True, memory_id=kw["memory_id"]))


def make_engine(policy):
    os.environ.setdefault("PIERS_WEIGHTS_ROOT", str(ROOT.parent/"weights"))
    cfg = read(CONFIG)
    if policy not in [*cfg["memory"]["policies"], "legacy"]:
        raise ValueError("Unknown policy")
    if (cfg["memory"]["peak"], cfg["memory"]["per_history"], cfg["observation"]["budget"]) != (1024,128,2):
        raise ValueError("The paired study requires 128 per history and two observations")
    mode = "class_aware" if policy in ("legacy","reuse") else "uncertainty_topk"
    engine = SemanticEngine(ROOT, "i2", 2, {"mode":mode}, cfg["observation"]["strategy"])
    sampler = None if policy == "legacy" else CachedRead(engine, policy)
    trace = sampler.trace if sampler else ReadTrace(engine, "legacy")
    return engine, sampler, trace


def observation_maps(rt, base, label, extras, online, weights):
    if len(extras) != 2 or any(w <= 0 for w in weights):
        raise ValueError("Two windows and positive weights required")
    coverage = rt.base_coverage()
    maps = {0: (base,label), 1: (online.astype(np.float16),online.argmax(0).astype(np.uint8))}
    covered = np.zeros(base.shape[-1], bool)
    for x, patch in extras:
        covered[(x+np.arange(patch.shape[-1])) % len(covered)] = True
    for w in weights:
        if w == 1:
            continue
        p, y, _ = rt.fuse_cuda(base,label,extras,coverage/w)
        if not np.array_equal(label[:,~covered], y[:,~covered]):
            raise ValueError("Changed an unobserved pixel")
        maps[w] = p.astype(np.float16), y
    return maps


def worker(job):
    policy, rows, out, cache = job
    engine, sampler, trace = make_engine(policy)
    cfg = read(CONFIG)
    for i, row in enumerate(rows):
        key = row["image_id"]
        verify(Path(row["path"]), row["input_sha256"])
        sampler.reset()
        def probe(base, label, extras, observe, online, result):
            maps = observation_maps(engine.rt, base, label, extras, online, cfg["observation"]["relative_weights"])
            maps[1] = (online.astype(np.float16), result)
            for w, (p, y) in maps.items():
                Image.fromarray(p.argmax(0).astype(np.uint8)).save(out/f"{key}_{w}.png")
                if w in (1, cfg["observation"]["primary"]):
                    np.savez(cache/f"{key}_{w}.npz", probs=p, label=y)
            if policy == "reuse":
                old = ROOT/"runs/study-observation/i2_i3"
                for w, suffix in ((0, "_B0"), (1, "")):
                    prev = np.asarray(Image.open(old/f"{key}{suffix}.png"))
                    if not np.array_equal(maps[w][0].argmax(0), prev):
                        raise ValueError(f"Baseline replay differs: {key}, weight={w}")
            return dict(extra_calls=0, weights=sorted(maps))

        _, _, audit = engine.predict(row["path"], observation_probe=probe)
        audit["trace"] = trace.summary(cfg["memory"]["peak"],2)
        audit["index_hits"] = sampler.hits
        audit["unique_blocks"] = len(sampler.cache)
        audit["policy"] = policy
        audit["input_sha256"] = row["input_sha256"]
        if (audit["memory_audit"]["fallbacks"] or sampler.hits+len(sampler.cache)!=88
                or audit["forward_calls"] != 20 or audit["ground_truth_reads"]):
            raise ValueError("Invalid compute budget")
        save(out/f"{key}.json",audit)
        if i % 20 == 0:
            print(policy, i, len(rows), key, sampler.hits, flush=True)
    return len(rows)


def run(args):
    cfg = read(CONFIG)
    rows = read(DENSE/"inputs/manifest.json")["images"]
    if args.limit:
        rows = rows[:args.limit]
    args.out.mkdir(parents=True, exist_ok=False)
    args.cache.mkdir(parents=True, exist_ok=False)
    policies = cfg["memory"]["policies"]
    shards = max(1, cfg["workers"]//len(policies))
    jobs = []
    for name in policies:
        folder, cache = args.out/name, args.cache/name
        folder.mkdir()
        cache.mkdir()
        jobs.extend((name, rows[j::shards], folder, cache) for j in range(min(shards,len(rows))))
    save(args.out/"protocol.json",dict(config=cfg, code=sha(Path(__file__)), images=len(rows),
                                       manifest=sha(DENSE/"inputs/manifest.json")))
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=cfg["workers"], max_tasks_per_child=1) as pool:
        n = sum(pool.map(worker, jobs))
    save(args.out/"complete.json",dict(images=n, wall_s=time.monotonic()-start))
    print("COMPLETED", n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    run(parser.parse_args())
