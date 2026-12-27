"""Fixed-peak SynPASS ablation: local key phase, quota, within-step and cross-step novelty."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import os
from pathlib import Path

from round9_i2 import (OUT as R9, ROOT, STEP, SYN, ScheduledReads, inputs, np,
                       quotas, read, save, sha)

OUT = ROOT / "runs/round10/memory"
ARMS = ("idx_flat", "idx_quota", "idx_erp", "idx_fresh")
SCHEDULE = {a: ("flat" if a == "idx_flat" else "fresh") for a in ARMS}
PAIRS = [("idx_fresh", "fresh"), ("idx_flat", "flat"), ("idx_quota", "idx_flat"),
         ("idx_erp", "idx_quota"), ("idx_fresh", "idx_erp"), ("idx_fresh", "idx_quota"),
         ("idx_fresh", "idx_flat"), ("idx_fresh", "indexed"), ("idx_fresh", "1024"),
         ("idx_fresh", "dense")]


def sources():
    return {name: sha(Path(__file__).with_name(name + ".py")) for name in
            ("round10_memory", "round9_i2", "round9_i2_rope", "study_controls", "study_inference")}


class IndexedSchedule(ScheduledReads):
    def __init__(self, engine):
        from round9_i2_rope import bind_cross_only, rotate_selected
        super().__init__(engine)
        self.rotation = rotate_selected
        attention = self.bank.sam_model.memory_attention
        cross = [layer.cross_attn_image for layer in attention.layers]
        if (len(cross) != 4 or len(set(cross)) != 4
                or any(layer.self_attn in cross for layer in attention.layers)):
            raise ValueError("Expected four distinct cross-attention modules")
        refs = [bind_cross_only(m, partial(self.rotate, i)) for i,m in enumerate(cross)]
        if any(r != refs[0] for r in refs):
            raise ValueError("Inconsistent cross-attention sources")
        self.implementation = refs[0]
        attention.register_forward_hook(self.end)

    def start(self, variant, check):
        self.reset(SCHEDULE[variant])
        self.variant = variant
        self.check = check
        self.checks = 0
        self.active = None
        self.layers = []

    def select(self, kw):
        # Keep the exact R9 selector, class reserve and quota rounding.
        # Forgetting the seen set before each block removes its penalty.
        if self.variant in ("idx_quota", "idx_erp"):
            self.history.clear()
        if self.variant == "idx_quota" and self.pending:
            # The R9 selector itself resets coverage for a step's first block.
            self.covered.zero_()
        return super().select(kw)

    def observe(self, module, args, kw):
        if self.active is not None or kw.get("num_obj_ptr_tokens", 0):
            raise ValueError("Unexpected attention dispatch")
        super().observe(module, args, kw)
        self.active = self.indices[-1]
        self.layers.append([])

    def rotate(self, layer, original, xq, xk, freqs_cis, repeat_freqs_k=False):
        torch, idx = self.torch, self.active
        if (idx is None or not repeat_freqs_k or layer != len(self.layers[-1])
                or xq.shape[-2] != 4096 or xk.shape[-2] != STEP or len(idx) != STEP
                or tuple(freqs_cis.shape) != (4096, xk.shape[-1] // 2)):
            raise ValueError("Unexpected rotary call")
        q, k = self.rotation(torch, original, xq, xk, freqs_cis, idx)
        if self.check and layer == 0:
            plan = quotas(self.arm, (len(self.lengths) - 1) % 8 + 1)
            # Each block has its own address space, even at the same local index.
            offsets = torch.cat([idx.new_full((size,), j * 4096) for j,size in enumerate(plan)])
            full_idx = offsets + idx
            scratch = xk.new_zeros((*xk.shape[:-2], len(plan)*4096, xk.shape[-1]))
            scratch.index_copy_(-2, full_idx, xk)
            oq, ok = original(xq, scratch, freqs_cis, repeat_freqs_k=True)
            if not torch.equal(q, oq) or not torch.equal(k, ok.index_select(-2, full_idx)):
                raise ValueError("Dense rotation and indexed rotation differ")
            self.checks += 1
        self.layers[-1].append(layer)
        return q, k

    def end(self, module, args, outputs):
        if self.active is None or self.layers[-1] != [0, 1, 2, 3]:
            raise ValueError("Missing key rotation")
        self.active = None

    def audit(self, report):
        if (self.active is not None or self.layers != [[0,1,2,3]] * 16
                or self.checks != 16 * self.check):
            raise ValueError("Incomplete cross-attention")
        trace, idx = super().audit(report)
        trace.update(layers=self.layers, dense_checks=self.checks, implementation=self.implementation)
        return trace, idx


def worker(job):
    from study_inference import SemanticEngine
    rows, out = job
    os.environ.setdefault("PIERS_WEIGHTS_ROOT", str(ROOT.parent / "weights"))
    engine = SemanticEngine(ROOT, "i2", 0, dict(mode="class_aware", budget=STEP, keep_ratio=STEP/32768))
    probe = IndexedSchedule(engine)
    records = []
    for i, row in enumerate(rows):
        key = row["image"]
        src = SYN / "images" / (key + ".png")
        if sha(src) != row["rgb"] or row["checkpoint"] != engine.checkpoint_sha256:
            raise ValueError("Image or checkpoint mismatch")
        for arm in ARMS:
            probe.start(arm, i == 0)
            prob, _, audit = engine.predict(src, project_on_device=True)
            trace, idx = probe.audit(audit)
            if prob.shape != (13, 400, 2048) or not np.isfinite(prob).all():
                raise ValueError("Invalid prediction")
            path = out / arm / (key + ".npz")
            with path.open("xb") as f:
                np.savez_compressed(f, base=prob.argmax(0).astype(np.uint8), indices=idx)
            audit.update(image=key, arm=arm, rgb=row["rgb"], sha=sha(path), trace=trace)
            log = path.with_suffix(".json")
            save(log, audit)
            records.append(dict(image=key, arm=arm, audit=sha(log)))
        print("four arms", key, i+1, "/", len(rows), flush=True)
    return records


def infer(args):
    rows = inputs()
    old = read(R9 / "protocol.json")
    source = sources()
    engine = sha(ROOT / "scripts/piers/full_model_semantic.py")
    if (old["rows"] != rows or old["pilot"] or old["arms"] != ["flat", "fresh"]
            or old["engine"] != engine or old["code"] != source["round9_i2"]
            or old["controls"] != source["study_controls"]):
        raise ValueError("Cohort, policy or engine differ from R9")
    if args.limit:
        rows = rows[:args.limit]
    out = args.out
    n = min(args.workers, len(rows))
    out.mkdir(parents=True, exist_ok=False)
    for a in ARMS:
        (out / a).mkdir()
    save(out / "protocol.json", dict(
        sources=source, engine=engine, decisions=sha(SYN / "decisions.json"),
        baseline=sha(R9 / "frozen.json"), rope=sha(R9.parent / "i2_rope/frozen.json"),
        rows=rows, workers=n, arms=ARMS, steps=16, tokens=9216, peak=STEP, forwards=18,
        quotas={a: [quotas(SCHEDULE[a], f) for f in range(1,9)] * 2 for a in ARMS},
        allocation="Cumulative ablation. All keys rotate at original local indices. Equal shares, "
                   "then double newest weight, then prefer ERP cells unseen this step, then prefer "
                   "unread source indices within each directional block. Class protection 15%.",
        primary="idx_fresh minus R9 fresh, all 80 routes, fixed peak 576, pooled 13-class mIoU (pp)",
        secondary="Ordered incremental ablations and historical controls. Effects depend on order.",
        contrasts=PAIRS, seed=1234, bootstrap=10000, unit="route", pilot=len(rows)!=80))
    with ProcessPoolExecutor(max_workers=n) as pool:
        records = sum(pool.map(worker, [(rows[i::n], out) for i in range(n)]), [])
    if len(records) != len(rows)*len(ARMS):
        raise ValueError("Incomplete inference")
    save(out / "frozen.json", dict(protocol=sha(out / "protocol.json"), records=records))
    print("Frozen", len(records), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("infer", "score"))
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="Pilot only")
    args = p.parse_args()
    if args.workers < 1 or not 0 <= args.limit <= 80:
        p.error("Check --workers or --limit")
    if args.stage == "infer":
        infer(args)
    else:
        from round10_memory_score import score
        score(args.out)
