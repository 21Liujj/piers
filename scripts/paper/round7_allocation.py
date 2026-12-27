"""Post-hoc budget allocation on actual cached one-window outcomes, never a new backbone run.

Choose images before opening score matrices. The primary policy uses a fixed
centered window on the top half by pre-observation, center-weighted TV.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/round7/allocation"
ARMS = ("reuse","medoid","outlier")


def read(f):
    return json.loads(f.read_text())


def save(f, obj):
    with f.open("x") as fp:
        json.dump(obj, fp, indent=2, allow_nan=False)


def decide(run):
    ids = read(run / "protocol.json")["ids"]
    plans = {}
    for arm in ARMS:
        tv = []
        for k in ids:
            row = read(run / arm / (k + ".json"))
            if row["ground_truth_reads"] or row["image_id"] != k:
                raise ValueError("Unpaired or non-frozen audit")
            tv.append(row["offline_probe"]["scores"]["joint"][2])
        # Tie-break on stable image IDs, not GT, weather, or logged order.
        order = np.lexsort((ids, -np.array(tv)))
        plans[arm] = {"scores":tv, "order":order.tolist()}
    return dict(ids=ids, plans=plans)


def iou(h):
    h = h.reshape(-1,13,13)
    t = np.diagonal(h, axis1=1, axis2=2)
    u = h.sum(1) + h.sum(2) - t
    return 100 * np.divide(t,u,out=np.zeros_like(t,dtype=float),where=u>0).mean(1)


def summarize(run, plan, syn):
    ids = plan["ids"]
    n = len(ids)
    groups = read(run / "protocol.json")["routes"] if syn else ids
    unique, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(1234)
    g = len(unique)
    w = np.vstack([np.ones(g), rng.multinomial(g, np.full(g, 1/g), 10000)])[:,inv]
    rand = rng.random((5000,n)).argsort(1).argsort(1)
    results = dict(images=n, groups=g, bootstrap="Fixed-decision paired cluster, conditional on selected batch",
                   uniform="mIoU of expected confusion. 5000 fixed-size random allocations reported separately.")
    for region in ("full","seam"):
        block = {}
        with np.load(run / "score" / (region + ".npz")) as f:
            if f["ids"].tolist() != ids or (syn and f["groups"].tolist() != groups):
                raise ValueError("Manifest and score order differ")
            for arm in ARMS:
                before = f[arm + "/base"].reshape(n,-1).astype(float)
                inc = f[arm + "/center"].reshape(n,-1) - before
                correct = np.trace(inc.reshape(n,13,13), axis1=1, axis2=2)
                order = np.array(plan["plans"][arm]["order"])
                total = w @ before
                all_inc = w @ inc
                block[arm] = {"base":float(iou(total[:1])[0]),
                              "center_all":float(iou(total[:1]+all_inc[:1])[0])}
                for pct in (25,50,75):
                    k = n * pct // 100
                    take = np.zeros(n, bool)
                    take[order[:k]] = True
                    chosen = iou(total + w[:,take] @ inc[take])
                    uniform = iou(total + (k/n) * all_inc)
                    diff = chosen - uniform
                    sampled = iou(total[:1] + (rand < k).astype(float) @ inc)
                    net = (w @ (correct * (take.astype(float) - k/n)))
                    block[arm][str(pct)] = dict(k=k, extra_per_image=k/n,
                        chosen=float(chosen[0]), uniform=float(uniform[0]),
                        delta_pp=[float(diff[0]), *np.quantile(diff[1:],[.025,.975]).tolist()],
                        random_mIoU95=np.quantile(sampled,[.025,.975]).tolist(),
                        random_ge_rate=float((1 + (sampled >= chosen[0]).sum())/(1 + len(sampled))),
                        net_delta=[float(net[0]), *np.quantile(net[1:],[.025,.975]).tolist()],
                        net_chosen=int(correct[take].sum()),
                        net_oracle_upper=int(np.sort(correct)[-k:].sum()))
        results[region] = block
    return results


if __name__ == "__main__":
    tasks = {"dense": ROOT / "runs/round6/vision", "syn": ROOT / "runs/round7/syn"}
    plans = {name:decide(run) for name,run in tasks.items()}
    OUT.mkdir(parents=True, exist_ok=False)
    save(OUT / "plans.json", plans)
    for name,run in tasks.items():
        result = summarize(run, plans[name], name == "syn")
        save(OUT / (name + ".json"), result)
        print(name, result["seam"]["reuse"]["50"], flush=True)
