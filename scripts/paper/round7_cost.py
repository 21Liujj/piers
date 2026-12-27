"""Batch-one A800 semantic-path comparison, separate from parallel accuracy jobs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from study_inference import ROOT, SemanticEngine, sha, np
from study_controls import ReadTrace
from round2_vision import CachedRead

ORDER = ("dense", "sparse", "reuse", "reuse", "sparse", "dense")
OUT = ROOT / "runs/round7/cost"
N, WARMUP = 12, 2
METRICS = ("wall_ms", "attention_ms", "selection_ms", "peak_mib", "reserved_mib",
           "input_mib", "token_count", "max_tokens")


def dump(file, obj):
    with file.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def block(index):
    os.environ.setdefault("PIERS_WEIGHTS_ROOT", str(ROOT.parent / "weights"))
    arm = ORDER[index]
    dense = arm == "dense"
    engine = SemanticEngine(ROOT, "dense" if dense else "i2", 0,
                            None if dense else {"mode": "class_aware"})
    cache = CachedRead(engine, "reuse") if arm == "reuse" else None
    trace = cache.trace if cache else ReadTrace(engine, arm)
    cuda = engine.torch.cuda
    volume = []

    def measure(module, args, kwargs):
        tensor = kwargs["memory"]
        volume.append(tensor.numel() * tensor.element_size())

    trace.bank.sam_model.memory_attention.register_forward_pre_hook(measure, with_kwargs=True)
    records = []
    rows = json.loads((ROOT / "runs/round5/dense/inputs.json").read_text())
    rows.sort(key=lambda row: row["input_sha256"])
    for j, row in enumerate(rows[:N + WARMUP]):
        path = Path(row["path"])
        if sha(path) != row["input_sha256"]:
            raise ValueError("Image changed")
        (cache or trace).reset()
        volume.clear()
        cuda.synchronize()
        cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        p, _, audit = engine.predict(path, project_on_device=True)
        cuda.synchronize()
        wall = 1000 * (time.perf_counter() - start)
        stats = trace.summary(32768 if dense else 1024, 0)
        if (audit["forward_calls"] != 18 or audit["ground_truth_reads"] or audit["weights_updated"]
                or audit["memory_audit"]["fallbacks"] or len(volume) != 16
                or (cache and cache.hits != 56)):
            raise ValueError("Unexpected compute path")
        if j >= WARMUP:
            records.append(dict(image=row["image_id"], block=index, arm=arm, wall_ms=wall,
                attention_ms=stats["attention_ms"], selection_ms=stats["selection_ms"],
                peak_mib=cuda.max_memory_allocated()/2**20, reserved_mib=cuda.max_memory_reserved()/2**20,
                input_mib=sum(volume)/2**20, token_count=sum(trace.lengths), max_tokens=max(trace.lengths),
                prediction=__import__("hashlib").sha256(p.argmax(0).astype(np.uint8).tobytes()).hexdigest()))
    dump(OUT / f"block{index}.json", dict(records=records, gpu=cuda.get_device_name(),
         torch=engine.torch.__version__, checkpoint=engine.checkpoint_sha256))
    print(index, arm, len(records), np.mean([r["wall_ms"] for r in records]), flush=True)


def summarize():
    data = [json.loads((OUT / f"block{i}.json").read_text()) for i in range(len(ORDER))]
    n = len(data[0]["records"])
    ids = [r["image"] for r in data[0]["records"]]
    if n != N or any([r["image"] for r in b["records"]] != ids for b in data):
        raise ValueError("Unpaired timing data")
    summary = dict(order=ORDER, images=n, warmup_per_block=WARMUP, script=sha(Path(__file__)),
                   gpu=data[0]["gpu"], torch=data[0]["torch"], arms={}, paired_mean_diff={},
                   scope="18 semantic calls, batch 1, file to output, instrumented, no I1 or I3. "
                         "Input volume counts only memory tensor bytes at attention entry, not DRAM traffic.")
    means = {}
    for arm in ORDER[:3]:
        rows = [b["records"] for i,b in enumerate(data) if ORDER[i] == arm]
        summary["arms"][arm] = {}
        for k in METRICS:
            values = np.array([[r[k] for r in rs] for rs in rows])
            means[arm,k] = values.mean(0)
            summary["arms"][arm][k] = dict(mean=float(values.mean()), p50=float(np.median(values)),
                                          p95=float(np.percentile(values, 95)))
    summary["sparse_reuse_mismatched_images"] = sum(
        data[1]["records"][i]["prediction"] != data[2]["records"][i]["prediction"] for i in range(n))
    ix = np.random.default_rng(1234).integers(n, size=(10000,n))
    for m, ref in (("reuse","dense"), ("reuse","sparse"), ("sparse","dense")):
        delta = {}
        for k in METRICS:
            d = means[m,k] - means[ref,k]
            delta[k] = [float(d.mean()), *np.quantile(d[ix].mean(1), [.025,.975]).tolist()]
        summary["paired_mean_diff"][m + "-" + ref] = delta
    dump(OUT / "summary.json", summary)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        block(int(sys.argv[1]))
    else:
        OUT.mkdir(parents=True, exist_ok=False)
        for i in range(len(ORDER)):
            if subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                        "--format=csv,noheader"], text=True).strip():
                raise RuntimeError("GPU shared; do not merge this run into the serial comparison")
            subprocess.run([sys.executable, "-B", __file__, str(i)], check=True)
        summarize()
