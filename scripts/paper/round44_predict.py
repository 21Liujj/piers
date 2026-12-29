"""Freeze the full R44 factorial masks and controls without opening annotations."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import subprocess
import time

import numpy as np

import round44_joint as joint
from round44_joint import (PUBLIC, ROOT, Outdoor, corrected, digest, fingerprint, guarded,
                           manifest, oof, posterior, read, require, save, visual)

OUT = ROOT / "runs/round44/joint_system"
PROTOCOL = PUBLIC / "protocol.json"
LOCK = PUBLIC / "predictions.json"
PLAN = read(joint.DESIGN)
MAIN = PLAN["arms"] + ["D18", "D18T"]
ARMS = MAIN + ["half_turn", *oof.residual.SHIFTS]
BLOCKS = [["000", "100", "001", "101", "D18", "D18T"], ["010", "110", "011", "111", *ARMS[10:]]]


def inputs():
    joint.main("verify")
    items, grids, meta, _, ids, heads = oof.inputs()
    rows = manifest(ROOT / "results/round10")
    models = read(oof.MODEL)["heads"]
    require(sorted(BLOCKS[0] + BLOCKS[1]) == sorted(ARMS) and len(set(ARMS)) == 21, "Arm partition")
    cfg = read(ROOT / "configs/piers/paper20261109/tasks.json")
    classes = cfg["densepass13"]["classes"]
    require(classes == cfg["synpass13"]["classes"] and len(classes) == 13, "Class order")
    sources = [Path(__file__), Path(joint.__file__), Path(visual.__file__), Path(oof.__file__),
               Path(oof.residual.__file__), Path(oof.prior.__file__), Path(guarded.__file__)]
    protocol = dict(design=digest(joint.DESIGN), code={path.name: digest(path) for path in sources},
                    reference=digest(oof.prior.REFERENCE / "frozen.json"), pilot=digest(joint.PILOT),
                    heads=digest(oof.MODEL), guard=digest(guarded.LOCK), checkpoint=visual.CHECKPOINT,
                    grid=digest(oof.prior.GRID / "grid.npz"), clip=read(oof.prior.GRID / "frozen.json")["weights"],
                    arms=ARMS, blocks=BLOCKS, classes=classes, calls=len(rows) * 48,
                    inputs=[dict(key=row["key"], rgb=row["rgb"], group=row["group"], part=row["part"], head=int(head))
                            for row, head in zip(rows, heads, strict=True)])
    tasks = [(row, item[1], grid, models[head]) for row, item, grid, head in zip(rows, items, grids, heads, strict=True)]
    require(ids.tolist() == meta["ids"].tolist() if isinstance(meta["ids"], np.ndarray) else ids.tolist() == meta["ids"],
            "Input order drift")
    return protocol, tasks


def predict(job):
    shard, sparse, rows = job
    model = Outdoor("s12" if sparse else "d12")
    geometry = PLAN["geometry"]
    previous = read(guarded.LOCK)["records"]
    pilot = read(joint.PILOT)["records"]
    samples, records = [], {}
    with model.t.no_grad():
        for step, (row, reference, grid, fit) in enumerate(rows, 1):
            key, path = row["key"], Path(row["path"])
            require(digest(path) == row["rgb"], "Changed RGB: " + key)
            word = oof.upsample(grid, key)
            masks = []
            for layout in ("linear", "circular"):
                logits = posterior(model, path, geometry[layout], geometry["group_order"])
                masks.extend(corrected(logits, word, fit))
            require(fingerprint(masks[2]) == reference[2 + sparse], "R16 drift: " + key)
            if sparse:
                masks.append(corrected(logits, word.roll(1024, 1), fit)[1])
                for shift in range(1, 11):
                    masks.append(corrected(logits, word.roll(-shift, 2), fit)[1])
            else:
                with np.load(guarded.MASKS / (key + ".npz"), allow_pickle=False) as archive:
                    old = archive["pred"]
                require(joint.sha256(old.tobytes()).hexdigest() == previous[key]["sha"]
                        and fingerprint(old[0]) == reference[0], "R38 drift: " + key)
                masks.extend([old[0], old[oof.ARMS.index("joint")]])
            del logits, word
            hashes = dict(zip(BLOCKS[sparse], map(fingerprint, masks), strict=True))
            require(key not in pilot or all(pilot[key][arm] == value for arm, value in hashes.items()), "Pilot drift: " + key)
            with (OUT / str(sparse) / (key + ".npz")).open("xb") as stream:
                np.savez_compressed(stream, pred=np.stack(masks))
            records[key] = hashes
            if shard == 0 and (step == 2 or step % 5 == 0):
                reading = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used",
                                                   "--format=csv,noheader,nounits"], text=True)
                percent, used = map(int, reading.strip().split(","))
                samples.append(dict(sparse=sparse, step=step, gpu_percent=percent, used_mib=used))
                print("GPU sample", samples[-1], flush=True)
    return records, samples


def run(stage, workers):
    protocol, tasks = inputs()
    require(2 <= workers <= 20 and workers % 2 == 0, "Expected an even worker count")
    if stage == "check":
        print("PASS", len(tasks), "images", len(ARMS), "arms", protocol["calls"], "visual calls")
        return
    require(not LOCK.exists() and not PROTOCOL.exists() and not OUT.exists(), "Existing R44 output")
    for block in (0, 1):
        (OUT / str(block)).mkdir(parents=True, exist_ok=False)
    save(PROTOCOL, protocol)
    started = time.monotonic()
    jobs = [(rank, sparse, tasks[rank::workers // 2]) for rank in range(workers // 2) for sparse in (0, 1)]
    records = {row["key"]: {} for row in protocol["inputs"]}
    samples = []
    with ProcessPoolExecutor(workers) as executor:
        for future in as_completed([executor.submit(predict, job) for job in jobs]):
            results, readings = future.result()
            for key, block in results.items():
                require(not records[key].keys() & block.keys(), "Duplicate mask")
                records[key].update(block)
            samples.extend(readings)
            print("Frozen masks", sum(map(len, records.values())), flush=True)
    require(all(set(values) == set(ARMS) for values in records.values()), "Incomplete mask set")
    require(protocol == read(PROTOCOL), "Protocol changed")
    elapsed = time.monotonic() - started
    save(LOCK, dict(protocol=digest(PROTOCOL), records=records, workers=workers, elapsed_s=elapsed, samples=samples))
    print("PASS frozen", len(records), "images", len(ARMS), "arms", round(elapsed, 2), "s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check", "freeze"])
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    run(args.stage, args.workers)