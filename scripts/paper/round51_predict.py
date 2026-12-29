"""PIERS R51. Factorial history selectors, matched concentration and controlled order reversal."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait
from hashlib import sha256
from pathlib import Path
import subprocess
import time

import numpy as np

import round50_predict as prev
from round50_predict import api, inputs, read_rgb, compute_pids, fingerprint, write
from round11_active import ROOT, digest, read, require

PUBLIC = ROOT / "results/round51"
OUT = ROOT / "runs/round51/pred"
DESIGN = PUBLIC / "design.json"
SPEC = PUBLIC / "protocol.json"
LOCK = PUBLIC / "predictions.json"
ARMS = ["ca128", "all4096", "top128", "grid128", "mixRand", "mixRandP", "mixEnt", "mixEntP"] + [
    "tileRand", "tileRandP", "tile128", "tileEntP", "matched", "reverse", "shift", "shiftRev", "guard"]
ANCHORS = ["ca128", "all4096", "top128", "grid128", "tile128"]
FACTORS = ARMS[4:12]
BUDGET = {a: 4096 if a == "all4096" else 128 for a in ARMS[:-1]}
MATCH = ["replaced", "entropy_delta", "abs_entropy_delta", "stratum_discrepancy"]
LOC = np.arange(4096)
CELL = LOC // 512 * 8 + LOC % 64 // 8


def rng_for(key):
    return np.random.Generator(np.random.PCG64(int.from_bytes(sha256(("r51/" + key).encode()).digest()[:8], "big")))


def concentrate(target, score, pseudo, cell_order, tie):
    """Preserve the tile winners' joint histogram on this exact incoming history."""
    require(np.isfinite(score).all() and score.min() >= 0 and score.max() < 8, "Entropy range")
    codes = pseudo.astype(np.int64) * 256 + np.floor(score * 32).astype(np.int64)
    _, strata = np.unique(codes, return_inverse=True)
    need = np.bincount(strata[target], minlength=strata.max() + 1)
    perm = np.lexsort((tie, cell_order[CELL], strata))
    seq = strata[perm]
    first = np.maximum.accumulate(np.where(np.r_[True, np.diff(seq) != 0], LOC, 0))
    idx = np.sort(perm[(LOC - first) < need[seq]])
    diff = np.abs(np.bincount(strata[idx], minlength=len(need)) - need).sum()
    require(len(idx) == 128 and diff == 0, "Unmatched history")
    residual = float(score[idx].astype(float).mean() - score[target].astype(float).mean())
    require(abs(residual) < 1/32, "Entropy mismatch")
    return idx, [128 - np.intersect1d(target, idx).size, residual, abs(residual), int(diff)]


def guard(base, proposed, part):
    """Pairwise diagnostic. Use both model outputs and no evaluation mask."""
    native = api.native(base) if part == "cvrg" else base
    allowed = (np.bincount(base.ravel(), minlength=13) >= 16) & (np.bincount(native.ravel(), minlength=13) >= 16)
    result = np.where(allowed[proposed], proposed, base)
    require(np.all(allowed[result[result != base]]), "Support veto")
    return result


class Probe(prev.Probe):
    def __init__(self):
        super().__init__()
        # Observe the exact pseudo-label map used by the bank, including its nearest-neighbour resizing.
        scope = self.model.bank.forward.__globals__
        original = scope["extract_rare_class_mask_from_labels"]

        def record(labels, rare_class_ids):
            rare = original(labels, rare_class_ids=rare_class_ids)
            self.captured = labels, rare
            return rare

        scope["extract_rare_class_mask_from_labels"] = record
        self.tile = self.t.arange(4096, device="cuda").reshape(8, 8, 16, 4).permute(0, 2, 1, 3).reshape(128, 32)

    def shared(self, x):
        # R50 checks input equality. Reverse lookups address the original *physical* window.
        i = self.index
        if self.arm in ("reverse", "shiftRev"):
            self.index = i // 3 * 3 + 2 - i % 3
        result = super().shared(x)
        self.index = i + 1
        return result

    def select(self, memory_tokens, rare_class_mask_hw, quota, rare_reserve_ratio=.15, base_score=None):
        if self.arm not in FACTORS and self.arm != "matched":
            return super().select(memory_tokens, rare_class_mask_hw, quota, rare_reserve_ratio, base_score)
        t = self.t
        require(quota == 128 and len(memory_tokens) == 4096 and base_score.shape == (4096,)
                and rare_class_mask_hw.numel() == 4096 and rare_reserve_ratio == .15, "Memory shape")
        mask = rare_class_mask_hw.reshape(-1) > 0
        score = base_score.float()
        j = len(self.chosen)
        groups = self.mix[j] if self.arm.startswith("mix") else self.tile
        priority = self.priority[j] if "Rand" in self.arm else score
        tab = priority[groups]
        choice = tab.argmax(1)
        if self.arm.endswith("P"):
            # Each protected group keeps its own spatial quota. An eligible group has a rare candidate.
            candidates = tab.masked_fill(~mask[groups], -t.inf)
            values, locations = candidates.max(1)
            selected = values.argsort(descending=True, stable=True)[:19]
            forced = t.zeros_like(values, dtype=t.bool).scatter_(0, selected, True) & values.isfinite()
            choice = t.where(forced, locations, choice)
        idx = groups.gather(1, choice[:, None]).flatten().sort().values
        if self.arm == "matched":
            labels, rare = self.captured
            require(labels.numel() == 4096 and t.equal(rare.reshape(-1) > 0, mask), "Different label source")
            subset, check = concentrate(idx.cpu().numpy(), score.cpu().numpy(), labels.reshape(-1).cpu().numpy(),
                                        self.cell_order[j], self.tie[j])
            self.match.append(check)
            idx = t.from_numpy(subset).to(score.device)
        self.chosen.append((idx, score, mask))
        return idx, False

    def scores(self, rgb):
        """Same two accumulators as R44. Always fuse in original order, even after reversing histories."""
        t, m = self.t, self.model
        pixels = api.cost.joint.periodic(rgb)
        tensor = t.from_numpy(pixels).permute(2, 0, 1).contiguous().float().div_(255)
        tensor = ((tensor - m.engine.mean) / m.engine.std).cuda()
        m.tokens, m.pending, m.indices, m.rotations = [], [], None, 0
        for field in ("calls", "fallbacks", "max_tokens"):
            m.engine.audit[field] = 0
        m.obj.vol = []
        geom = api.cost.PLAN["geometry"]
        buffers = t.zeros((2, 13, 400, 2048), device="cuda", dtype=t.float32)
        delta = 256 if self.arm in ("shift", "shiftRev") else 0
        for position, group in enumerate(geom["group_order"]):
            m.bank._init_output_dict_source()
            m.obj.cache = {}
            starts = [(s + delta) % 2048 for s in geom["circular"][group]]
            canvas = buffers[position // 2]
            probs = {}
            order = starts[::-1] if self.arm in ("reverse", "shiftRev") else starts
            for frame, start in enumerate(order):
                patch = tensor.index_select(2, (m.col + 2 * start) % 4096)
                logits = m.model(frame, patch.unsqueeze(0).contiguous())[0]
                probs[start] = logits[0].float().index_select(1, m.rows)[:, :, ::2].softmax(0).mul_(m.taper)
                del logits
            for start in starts:
                prob = probs.pop(start)
                width = min(512, 2048 - start)
                canvas[:, :, start:start + width].add_(prob[:, :, :width])
                if width < 512:
                    canvas[:, :, :512 - width].add_(prob[:, :, width:])
        scores = buffers[0].add_(buffers[1])
        scores.div_(scores.sum(0))
        m.bank._init_output_dict_source()
        m.obj.cache = {}
        require(m.tokens == self.trace(m.arm) and not m.engine.audit["fallbacks"] and not m.pending
                and m.rotations == 32 and bool(t.isfinite(scores).all()), "History trace")
        return scores

    def run(self, row, ref, debug=False):
        key, rgb = row["key"], read_rgb(row)
        fit = read(api.oof.MODEL)["heads"][row["head"]]
        self.phase = sha256(("grid50/" + key).encode()).digest()[0] % 32
        rng = rng_for(key)
        self.mix = self.t.tensor(np.stack([rng.permutation(4096) for _ in range(8)]), device="cuda").view(8, 128, 32)
        self.priority = self.t.tensor(np.stack([rng.permutation(4096) for _ in range(8)]),
                                      device="cuda", dtype=self.t.float32)
        self.cell_order = [rng.permutation(64) for _ in range(8)]
        self.tie = [rng.permutation(4096) for _ in range(8)]
        self.windows, self.match = [], []
        out, hashes, stats = [], [], []
        with self.t.no_grad():
            word = self.text.encode(self.t, rgb)
            for arm in ARMS[:-1]:
                if arm == "shift":
                    self.windows = []
                self.arm, self.k = arm, BUDGET[arm]
                self.chosen, self.hits, self.index, self.rechecking = [], 0, 0, False
                pred = api.corrected(api.cost.quantize(self.scores(rgb)), word, fit)
                stats.append(self.diagnostics())
                pair = [fingerprint(m) for m in pred]
                if arm in ANCHORS:
                    require(pair == ref["sha"][prev.ARMS.index(arm)], f"Anchor drift: {key} {arm}")
                if debug:
                    print(key, arm, stats[-1][:2], "peak MiB", self.t.cuda.max_memory_reserved() >> 20, flush=True)
                out.append(np.stack(pred))
                hashes.append(pair)
        self.windows = []
        new = np.stack([guard(a, b, row["part"]) for a, b in zip(out[0], out[ARMS.index("tile128")], strict=True)])
        hashes.append([fingerprint(m) for m in new])
        out.append(new)
        require(len(self.match) == 8, "Matched histories")
        return np.stack(out), dict(sha=hashes, diagnostics=stats, match=self.match)


def reference():
    return read(prev.LOCK)["records"]


def protocol():
    prev.verify()
    design = read(DESIGN)
    require(design["arms"] == ARMS and design["anchors"] == ANCHORS, "Design mismatch")
    files = [DESIGN, Path(__file__).resolve(), prev.LOCK, prev.SPEC, prev.PUBLIC / "paired.npz"]
    return dict(files={p.relative_to(ROOT).as_posix(): digest(p) for p in files}, inputs=inputs(),
                arms=ARMS, budgets=BUDGET, matching=MATCH, diagnostics=prev.FIELDS,
                factors=FACTORS, settings=["raw", "text"], layout=api.cost.PLAN["geometry"]["circular"],
                ordering=api.cost.PLAN["geometry"]["group_order"], phases=[0, 256])


def audit(spec, records):
    refs = reference()
    require(len(records) == 176 and list(records) == [row["key"] for row in spec["inputs"]], "Membership")
    for key, row in records.items():
        hashes = row["sha"]
        require(len(hashes) == len(ARMS) and all(len(x) == 2 and all(len(bytes.fromhex(h)) == 32 for h in x)
                                                  for x in hashes), "Malformed mask hashes")
        for a in ANCHORS:
            require(hashes[ARMS.index(a)] == refs[key]["sha"][prev.ARMS.index(a)], "Anchor drift")
        values = np.array(row["diagnostics"])
        require(values.shape == (len(ARMS)-1, len(prev.FIELDS)) and np.isfinite(values).all(), "Selection summary")
        for arm, (count, rare, total, selected, available, overlap, effective) in zip(ARMS[:-1], values, strict=True):
            k = BUDGET[arm]
            require(1 <= effective <= count <= 64 and 0 <= rare <= min(k, available) and available <= 4096
                    and 0 <= overlap <= k, "Budget accounting")
            if arm.startswith(("tile", "grid", "all")):
                require(count == effective == 64, "Coverage")
        matched = np.array(row["match"])
        require(matched.shape == (8, 4) and np.isfinite(matched).all()
                and np.all((matched[:, 0] >= 0) & (matched[:, 0] <= 128))
                and np.all(np.abs(matched[:, 1]) == matched[:, 2]) and matched[:, 2].max() < 1/32
                and not matched[:, 3].any(), "Selection mismatch")


def verify():
    spec = protocol()
    lock = read(LOCK)
    require(spec == read(SPEC) and lock["protocol"] == digest(SPEC), "Protocol drift")
    audit(spec, lock["records"])
    print("PASS R51 lock", len(spec["inputs"]), "images,", 2 * len(ARMS), "masks/image")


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
