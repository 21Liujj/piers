"""Index the rotary phase of memory keys by the original local 64x64 position."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import inspect
import os
from pathlib import Path
import re
from types import FunctionType, MethodType

from round6_vision import ROOT, Representatives, SemanticEngine, np, sha, save
from round7_syn import read

OUT = ROOT / "runs/round9/i2_rope"
MATCH = ROOT / "runs/round8/matched"
SYN = ROOT / "runs/round8/seam"
DENSE = ROOT / "runs/round6/vision/reuse"
TOKENS = [128 * f for f in range(1, 9)] * 2


def rows_for(profile):
    frozen = read(MATCH / "frozen.json")["records"]
    refs = {r["key"]: r for r in frozen}
    if len(refs) != 180 or len(frozen) != 180:
        raise ValueError("Expected R8 matched inputs")
    if profile == "syn":
        source = read(SYN / "decisions.json")
        if source["protocol"] != sha(SYN / "protocol.json"):
            raise ValueError("R8 SynPASS protocol mismatch")
        samples = [(r["image"], r["route"], SYN / "images" / (r["image"] + ".png"),
                    r["rgb"], r["checkpoint"], r["sha"]) for r in source["records"]]
    else:
        samples = []
        for r in read(ROOT / "runs/round5/dense/inputs.json"):
            k = r["image_id"]
            b = read(DENSE / (k + ".json"))
            if b["input_sha256"] != r["input_sha256"] or b["trace"]["tokens"][:16] != TOKENS:
                raise ValueError("DensePASS sparse baseline mismatch")
            samples.append((k, k, Path(r["path"]), r["input_sha256"], b["checkpoint_sha256"],
                            b["predictions_sha256"]))
    n = 80 if profile == "syn" else 100
    if len(samples) != n or any(len({r[i] for r in samples}) != n for i in (0, 1)):
        raise ValueError("Unpaired images or groups")
    rows = []
    for k, group, path, rgb, ckpt, sparse_sha in samples:
        if (not re.fullmatch(r"[\w-]+", k) or refs[k]["input_sha"] != rgb
                or refs[k]["checkpoint"] != ckpt):
            raise ValueError(f"Unpaired R8 inputs: {k}")
        rows.append(dict(key=k, profile=profile, group=group, path=str(path), rgb=rgb,
                         checkpoint=ckpt, sparse=sparse_sha, dense=refs[k]["sha"]))
    return rows


def rotate_selected(torch, original, q, k, freqs, idx):
    # The stock function computes the query rotation unchanged with empty K.
    q_out, _ = original(q, k[..., :0, :], freqs)
    pairs = torch.view_as_complex(k.float().reshape(*k.shape[:-1], -1, 2))
    k_out = torch.view_as_real(pairs * freqs.index_select(0, idx)).flatten(3)
    return q_out, k_out.type_as(k)


def bind_cross_only(cross, callback):
    # A private function namespace per instance keeps all self-attention,
    # other models, and the original transformer module completely untouched.
    fn = cross.forward.__func__
    raw = fn.__globals__["apply_rotary_enc"]
    if (not cross.rope_k_repeat or "apply_rotary_enc" not in fn.__code__.co_names
            or raw.__name__ != "apply_rotary_enc"):
        raise ValueError("Cannot isolate the memory cross-attention implementation")
    scope = dict(fn.__globals__, apply_rotary_enc=partial(callback, raw))
    bound = FunctionType(fn.__code__, scope, fn.__name__, fn.__defaults__, fn.__closure__)
    bound.__kwdefaults__ = fn.__kwdefaults__
    cross.forward = MethodType(bound, cross)
    return dict(transformer=sha(Path(inspect.getsourcefile(fn))), rotary=sha(Path(inspect.getsourcefile(raw))),
                cross_class=type(cross).__module__ + "." + type(cross).__name__,
                rotation=raw.__module__ + "." + raw.__name__)


class PositionProbe(Representatives):
    """Reuse R8's class-protected retrieval, including its per-direction cache."""
    def __init__(self, engine):
        super().__init__(engine)
        attention = engine.model.memory_bank.sam_model.memory_attention
        cross = [layer.cross_attn_image for layer in attention.layers]
        if (len(cross) != 4 or len(set(cross)) != 4
                or any(layer.self_attn in cross for layer in attention.layers)):
            raise ValueError("Expected four separate memory cross-attention modules")
        self.sources = [bind_cross_only(m, partial(self.rotate, i)) for i, m in enumerate(cross)]
        attention.register_forward_pre_hook(self.begin_memory, with_kwargs=True)
        attention.register_forward_hook(self.end_memory)

    def begin_image(self, check_reference):
        self.reset("reuse")
        self.pending, self.reads, self.layers, self.failures = [], [], [], []
        self.active = None
        self.check_reference = check_reference
        self.dense_checks = 0

    def capture(self, module, args, outputs):
        if args[0] != self.calls % 9 or self.calls >= 18:
            raise ValueError("Wrong model pass order")
        self.calls += 1

    def retrieve(self, **kw):
        try:
            f, t = map(int, re.search(r"_f(\d+)_p(\d+)_", kw["memory_id"]).groups())
            prev = f - (self.engine.model.memory_bank.num_maskmem - t)
            if (f != len(self.reads) % 8 + 1 or prev != len(self.pending)
                    or self.calls != len(self.reads) // 8 * 9 + f
                    or kw["mode"] != "class_aware" or kw["target_tokens"] is not None):
                raise ValueError("Unexpected block order")
            feats, pos, idx, stats = super().retrieve(**kw)
            if len(idx) != 128 or stats.fallback_used or stats.mask_shape_mismatch:
                raise ValueError("Unexpected source selection")
            self.pending.append((kw["memory_tokens"].index_select(0, idx),
                                 kw["pos_tokens"].index_select(0, idx), idx))
            return feats, pos, idx, stats
        except Exception as e:
            self.failures.append(repr(e))
            raise

    def begin_memory(self, module, args, kw):
        torch = self.engine.torch
        slot = len(self.reads)
        if (self.failures or self.active is not None or slot >= 16 or len(self.pending) != 1 + slot % 8
                or kw.get("num_obj_ptr_tokens", 0) != 0):
            raise ValueError(("Invalid memory dispatch", self.failures))
        for i, name in enumerate(("memory", "memory_pos")):
            ref = torch.cat([v[i] for v in self.pending])
            actual = kw[name]
            if (len(actual) != TOKENS[slot] or actual.dtype != ref.dtype
                    or not torch.equal(actual, ref) or not torch.isfinite(actual).all()):
                raise ValueError(f"Invalid gathered {name} at step {slot}")
        self.active = torch.cat([v[2] for v in self.pending])
        self.reads.append(self.active)
        self.layers.append([])
        self.pending.clear()

    def rotate(self, layer, original, xq, xk, freqs_cis, repeat_freqs_k=False):
        torch = self.engine.torch
        idx = self.active
        if (idx is None or not repeat_freqs_k or layer != len(self.layers[-1])
                or xq.shape[-2] != 4096 or xk.shape[-2] != len(idx)
                or tuple(freqs_cis.shape) != (4096, xk.shape[-1] // 2)):
            raise ValueError("Unexpected rotary call or lost memory alignment")
        q, k = rotate_selected(torch, original, xq, xk, freqs_cis, idx)
        if self.check_reference and layer == 0:
            # Diagnostic on the first image of each worker. At selected sites
            # the ordinary dense rotation must give exactly these keys. The
            # expanded scratch tensor is never passed into attention.
            blocks = len(idx) // 128
            global_idx = idx + torch.arange(len(idx), device=idx.device) // 128 * 4096
            scratch = xk.new_zeros((*xk.shape[:-2], blocks * 4096, xk.shape[-1]))
            scratch.index_copy_(-2, global_idx, xk)
            oq, ok = original(xq, scratch, freqs_cis, repeat_freqs_k=True)
            if not torch.equal(q, oq) or not torch.equal(k, ok.index_select(-2, global_idx)):
                raise ValueError("Query or selected key differs from dense rotary reference")
            self.dense_checks += 1
        self.layers[-1].append(layer)
        return q, k

    def end_memory(self, module, args, outputs):
        if self.active is None or self.layers[-1] != [0, 1, 2, 3]:
            raise ValueError("The indexed rotary path was bypassed")
        self.active = None

    def audit(self, report):
        m = report["memory_audit"]
        trace = self.trace.summary(1024, 0)
        if (self.failures or self.pending or self.active is not None or self.calls != 18
                or len(self.cache) != 16 or self.trace.lengths != TOKENS or m["calls"] != 16
                or m["max_tokens"] != 1024 or m["fallbacks"] or report["I3_budget"]
                or report["ground_truth_reads"] or report["weights_updated"] or report["forward_calls"] != 18
                or self.layers != [[0, 1, 2, 3]] * 16 or self.dense_checks != 16 * self.check_reference):
            raise ValueError(("Audit failed", self.failures, self.layers, m))
        idx = self.engine.torch.cat(self.reads).cpu().numpy().reshape(72, 128)
        validate_indices(idx)
        # Timings contain diagnostic hooks and are not benchmark measurements.
        return idx.astype(np.uint16), dict(tokens=trace["tokens"], duplicate_cells=trace["duplicate_cells"],
            layers=self.layers, dense_checks=self.dense_checks, reads=len(idx), forwards=self.calls,
            gathered_features_positions_verified=True, implementation=self.sources[0])


def validate_indices(idx):
    if (idx.shape != (72, 128) or idx.min() < 0 or idx.max() >= 4096
            or (np.diff(idx.astype(np.int32), axis=1) <= 0).any()):
        raise ValueError("Invalid source indices")
    # Every older block must keep the same indices throughout its traversal.
    for direction in idx.reshape(2, 36, 128):
        for f in range(1, 9):
            start = f * (f - 1) // 2
            if not np.array_equal(direction[start:start+f], direction[-8:][:f]):
                raise ValueError("Source index reuse changed")


def worker(job):
    rows, out = job
    os.environ.setdefault("PIERS_WEIGHTS_ROOT", str(ROOT.parent / "weights"))
    engine = SemanticEngine(ROOT, "i2", 0, dict(mode="class_aware"))
    probe = PositionProbe(engine)
    records = []
    for i, row in enumerate(rows):
        k = row["key"]
        source = Path(row["path"])
        if row["rgb"] != sha(source) or engine.checkpoint_sha256 != row["checkpoint"]:
            raise ValueError("Unpaired RGB or checkpoint")
        probe.begin_image(i == 0)
        p, _, report = engine.predict(source, project_on_device=True)
        indices, trace = probe.audit(report)
        if p.shape != (13, 400, 2048) or not np.isfinite(p).all():
            raise ValueError("Invalid probabilities")
        file = out / (k + ".npz")
        with file.open("xb") as f:
            np.savez_compressed(f, base=p.argmax(0).astype(np.uint8), indices=indices)
        report.update(key=k, rgb=row["rgb"], trace=trace, prediction=sha(file))
        save(file.with_suffix(".json"), report)
        records.append(dict(key=k, audit=sha(file.with_suffix(".json"))))
        if i % 5 == 0:
            print(k, i+1, "/", len(rows), "dense_checks", trace["dense_checks"], flush=True)
    return records


def infer(args):
    rows = sum([rows_for(profile) for profile in args.profiles], [])
    if len({r["key"] for r in rows}) != len(rows) or len({r["checkpoint"] for r in rows}) != 1:
        raise ValueError("Inconsistent cohort")
    if args.limit:
        rows = rows[:args.limit]
    n = min(args.workers, len(rows))
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    save(out / "protocol.json", dict(code=sha(Path(__file__)), runner=sha(Path(__file__).with_name("round6_vision.py")),
        engine=sha(ROOT / "scripts/piers/full_model_semantic.py"), matched=sha(MATCH / "frozen.json"),
        rows=rows, profiles=args.profiles, pilot=bool(args.limit), workers=n, tokens=TOKENS, forwards=18,
        primary="Indexed key RoPE minus R8 class_aware 1024, all-image 13-class mIoU, each dataset",
        secondary="Indexed key RoPE minus R8 dense 32768. Exploratory historical cohorts.",
        method="128 class-protected entropy picks per source, reuse by direction, local source index "
               "for rotary phase of memory keys only. Recursion may change later features and picks.",
        bootstrap=10000, seed=1234))
    with ProcessPoolExecutor(max_workers=n) as pool:
        records = sum(pool.map(worker, [(rows[i::n], out) for i in range(n)]), [])
    if len(records) != len(rows):
        raise ValueError("Insufficient predictions")
    save(out / "frozen.json", dict(protocol=sha(out / "protocol.json"), records=records))
    print("Frozen", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("infer", "score"))
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--profiles", nargs="+", choices=("syn", "dense"), default=["syn", "dense"])
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    if args.limit < 0 or args.workers < 1 or len(set(args.profiles)) != len(args.profiles):
        p.error("Invalid limit, workers or profiles")
    if args.stage == "infer":
        infer(args)
    else:
        from round9_i2_rope_score import score
        score(args.out)
