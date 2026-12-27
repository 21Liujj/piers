"""Instrumentation and inference-only counterfactuals, isolated from the paper variants."""
import itertools
import re

import numpy as np
from PIL import Image


STARTS = (1664, 1728, 1792, 1856, 1920)
PAIRS = [(x, y) for x, y in itertools.permutations(STARTS, 2) if abs(x-y) >= 128]


def erp_cells(local, frame, reverse):
    # 1024px / 64 = 16px per cell; the FoV stride is 384px = 24 cells.
    start = (8-frame if reverse else frame)*24
    return (local // 64) * 256 + (local % 64 + start) % 256


class ReadTrace:
    def __init__(self, engine, variant):
        self.variant = variant
        self.torch = engine.torch
        self.bank = engine.model.memory_bank
        self.reset()
        self.bank.sam_model.memory_attention.register_forward_pre_hook(self.start, with_kwargs=True)
        self.bank.sam_model.memory_attention.register_forward_hook(self.end)
        if engine.memory == "i2":
            self.original = self.bank.sparse_retriever.retrieve
            self.bank.sparse_retriever.retrieve = self.retrieve

    def reset(self):
        self.lengths, self.attention, self.selector, self.groups = [], [], [], []
        self.selected = []
        self.seen = None

    def event(self):
        e = self.torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def start(self, module, args, kwargs):
        self.lengths.append(int(kwargs["memory"].shape[0]))
        if self.selected:
            self.groups.append(self.torch.cat(self.selected))
            self.selected = []
            self.seen = None
        self.begin = self.event()

    def end(self, module, args, output):
        self.attention.append((self.begin, self.event()))

    def retrieve(self, **kw):
        torch = self.torch
        begin = self.event()
        match = re.search(r"_f(\d+)_p(\d+)_", kw["memory_id"])
        if not match or tuple(kw["spatial_shape"]) != (64, 64):
            raise ValueError("Incompatible memory layout")
        frame, t_pos = map(int, match.groups())
        previous = frame - (self.bank.num_maskmem - t_pos)
        if not 0 <= previous <= 8:
            raise ValueError("Unexpected previous frame")
        slot = len(self.lengths)
        reverse = 8 <= slot < 16 or slot == 17
        if self.variant == "dispersed":
            if self.seen is None:
                self.seen = torch.zeros(64*256, device="cuda", dtype=torch.bool)
            cells = erp_cells(torch.arange(4096, device="cuda"), previous, reverse)
            score = kw["uncertainty_map"]
            # Keep the same class reserve and per-block K; prefer as-yet unread cells.
            kw["uncertainty_map"] = score - self.seen[cells].float() * (score.max()-score.min()+1)
        feats, pos, idx, stats = self.original(**kw)
        if self.variant == "grid":
            grid = torch.arange(128, device="cuda")
            idx = (grid // 16 * 8 + 4)*64 + (grid % 16 * 4 + 2)
            feats = kw["memory_tokens"].index_select(0, idx)
            pos = kw["pos_tokens"].index_select(0, idx)
        self.selector.append((begin, self.event()))
        if slot < 16:
            locations = erp_cells(idx, previous, reverse)
            self.selected.append(locations)
            if self.seen is not None:
                self.seen[locations] = True
        return feats, pos, idx, stats

    def summary(self, cap, extras):
        expected = [cap*i//8 for i in range(1, 9)]*2 + [cap]*extras
        if self.lengths[:len(expected)] != expected:
            raise ValueError(f"Actual memory lengths {self.lengths} differ from {expected}")
        if cap != 32768 and (len(self.groups) != 16 or len(self.selector) != 72 + 8*extras):
            raise ValueError("Sparse retrieval failed or history was not fully observed")
        duplicate = sum(x.numel()-np.unique(x.cpu().numpy()).size for x in self.groups)
        return dict(tokens=expected, duplicate_cells=int(duplicate),
                    attention_ms=sum(a.elapsed_time(b) for a,b in self.attention[:16]),
                    selection_ms=sum(a.elapsed_time(b) for a,b in self.selector[:72]))


def observe_all(engine, folder, cache, key, seed):
    """Re-use each directional observation; save projections of all feasible plans."""
    def probe(base, label, extras, observe, online, result):
        rt = engine.rt
        start = [x for x, _ in extras]
        if len(start) != 2 or abs(start[0]-start[1]) < 128:
            raise ValueError("Expected an adaptive pair")
        evidence = {(i, x): (x, p) for i, (x, p) in enumerate(extras)}
        extra_calls = 0
        if engine.memory == "i2":
            for i, x in itertools.product(range(2), STARTS):
                if (i, x) not in evidence:
                    evidence[i, x] = observe(i, x)
                    extra_calls += 1
        coverage = rt.base_coverage()
        p0, y0, _ = rt.fuse_cuda(base, label, [], coverage)
        if not np.array_equal(y0, label):
            raise ValueError("B=0 identity failed")
        np.savez(cache / engine.memory / f"{key}.npz", probs=p0.astype(np.float16), label=y0)
        Image.fromarray(p0.astype(np.float16).argmax(0).astype(np.uint8)).save(folder / f"{key}_B0.png")
        plans = [tuple(start)]
        if engine.memory == "i2":
            plans = PAIRS + [(x,) for x in STARTS] + [(1792,1792)]
        predictions = {}
        for plan in plans:
            selected = [evidence[i, x] for i, x in enumerate(plan)]
            p, y, _ = rt.fuse_cuda(base, label, selected, coverage)
            cols = np.zeros(2048, bool)
            for x in plan:
                cols[(x+np.arange(512))%2048] = True
            if not np.array_equal(y[:, ~cols], label[:, ~cols]):
                raise ValueError("Changed outside the observation")
            if list(plan) == start:
                if not np.array_equal(y, result) or not np.array_equal(p, online):
                    raise ValueError("Offline replay differs from online")
            predictions["_".join(map(str, plan))] = p.astype(np.float16).argmax(0).astype(np.uint8)
        if engine.memory == "i2":
            from seam_core import centrality
            risk = rt.risk_cuda(base).mean(0)
            risk[128:-128] = 0
            quality = {}
            for x in STARTS:
                q = np.zeros(2048)
                q[(x + np.arange(512)) % 2048] = centrality(512)
                quality[x] = q
            optimal = max(PAIRS, key=lambda pair: risk @ (1-(1-quality[pair[0]])*(1-quality[pair[1]])))
            rng = np.random.default_rng(seed)
            random = PAIRS[rng.integers(len(PAIRS))]
            predictions["coverage"] = predictions["_".join(map(str, optimal))]
            predictions["random"] = predictions["_".join(map(str, random))]
            predictions["random1"] = predictions[str(STARTS[rng.integers(len(STARTS))])]
            predictions["adaptive1"] = predictions[str(start[0])]
            # Same observations, equal patch weights instead of confidence/centrality.
            den = np.broadcast_to(coverage, label.shape).copy()
            num = p0*den
            for x, patch in extras:
                col = (x+np.arange(512)) % 2048
                p = patch.astype(np.float32)
                num[:, :, col] += p / p.sum(0).clip(min=1e-8)
                den[:, col] += 1
            predictions["equal"] = (num/den).astype(np.float16).argmax(0).astype(np.uint8)
            np.savez_compressed(folder / f"{key}_plans.npz", **predictions)
        return dict(extra_calls=extra_calls, replay_equal=True, plans=len(plans))
    return probe
