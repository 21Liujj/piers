"""Recompute headline metrics from the portable bundle, without torch, labels or SSH."""
from pathlib import Path
import argparse
import json
import numpy as np


def check(x, ref):
    np.testing.assert_allclose(x, ref, rtol=1e-8, atol=1e-8)


def iou(values):
    h = np.asarray(values, dtype=float).reshape(-1,13,13).sum(0)
    t = np.diag(h)
    return 100 * np.mean(t / np.maximum(h.sum(0) + h.sum(1) - t, 1))


def verify(root):
    def get(name):
        return json.loads((root/name).read_text(encoding="utf8"))
    for profile in ["source","dense","sparse","wild"]:
        stem = f"round6/joint/{profile}/score/"
        m = get(stem+"metrics.json")
        with np.load(root / (stem+"per_image.npz")) as z:
            for name, spec in m["methods"].items():
                _, c, h, g = z["counts_"+name].sum(0)
                check([c-h,g],[spec["net"]]*2)
                if profile != "wild":
                    check(iou(z["hist_"+name]),spec["mIoU"])
        if profile != "source":
            stem = f"round7/adapt/{profile}/"
            am = get(stem+"metrics.json")
            with np.load(root / (stem+"per_image.npz")) as z:
                for name, spec in am["methods"].items():
                    check(z[name][:,4].sum(),spec["net"])
                    if name in ("bilinear","r3"):
                        check(spec["net"],m["methods"][name]["net"])
    for profile in ["dense","sparse"]:
        stem = f"round8/masks/{profile}/"
        m = get(stem+"metrics.json")
        with np.load(root / (stem+"per_image.npz")) as z:
            for name, block in zip(z["arms"],z["tp_fp_fn"].sum(0)):
                score = 100 * (block[0]/block.sum(0)).mean()
                check(score,m["arms"][name]["mask11"])
                if name == "prior":
                    check(score,get(f"round6/joint/{profile}/score/metrics.json")["methods"]["r3"]["mask11"])
    timing = get("round7/cost/summary.json")
    for arm, met in timing["arms"].items():
        batches = [get(f"round7/cost/block{i}.json")["records"]
                   for i,v in enumerate(timing["order"]) if v == arm]
        for k,v in met.items():
            check(np.mean([r[k] for rows in batches for r in rows]),v["mean"])
    with np.load(root/"round8/memory/score/full.npz") as z:
        for arm,m in get("round8/memory/score/metrics.json")["full"]["arms"].items():
            check(iou(z[arm]),m["miou"])
    plans = get("round7/allocation/plans.json")
    for ds,run in [("dense","round6/vision"),("syn","round7/syn")]:
        for region in ["seam","full"]:
            reports = get(f"round7/allocation/{ds}.json")[region]
            with np.load(root / f"{run}/score/{region}.npz") as z:
                if z["ids"].tolist() != plans[ds]["ids"]:
                    raise ValueError("Mixed allocation manifest")
                for arm in ["reuse","medoid","outlier"]:
                    b,c = z[arm+"/base"],z[arm+"/center"]
                    rank = plans[ds]["plans"][arm]["order"]
                    for pct in ("25","50","75"):
                        row = reports[arm][pct]
                        take = np.zeros(len(rank),bool)
                        take[rank[:row["k"]]] = True
                        v = iou(np.where(take[:,None,None],c,b))
                        r = iou(b.astype(float)*(1-take.mean()) + c.astype(float)*take.mean())
                        check([v,r,v-r],[row["chosen"],row["uniform"],row["delta_pp"][0]])
    decisions = get("round8/seam/decisions.json")
    with np.load(root/"round8/seam/paired.npz") as z:
        if set(z["ids"]) & set(plans["syn"]["ids"]):
            raise ValueError("Image overlap between replications")
        for region in ["seam","full"]:
            m = get("round8/seam/metrics.json")[region]["mIoU"]
            check(iou(z[region].mean(1)),m["uniform"])
            for arm, indices in decisions["indices"].items():
                select = np.zeros(80,int)
                select[indices] = 1
                check(select.sum(),40)
                check(iou(z[region][np.arange(80),select]),m[arm])
    for ds,metrics in get("round8/matched/metrics.json").items():
        with np.load(root / f"round8/matched/{ds}.npz") as z:
            check([iou(z["hist"][:,i]) for i in range(2)],[metrics["dense"],metrics["reuse"]])
    budget = get("round8/budget/metrics.json")
    with np.load(root/"round8/budget/paired.npz") as z:
        for i, name in enumerate(("dense", "4096", "1024")):
            check(iou(z["hist"][:,i]), budget[name])
    print("OK: candidate decisions, masks, timing, memory, allocation, replication and matched accuracy")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[2]/"results/thesis_20261227")
    verify(p.parse_args().root)
