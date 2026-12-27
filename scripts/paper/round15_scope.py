"""R15 paired semantic-only Area5 scope audit. Read two public NPZs, write JSON to stdout."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import numpy as np

ROOT = Path(__file__).resolve().parents[2]/"results"
FILES = {
    "round14/original/paired.npz": "6bc30ffa020458bfe1ffb51d611afdad26b98ca015bbed4f0fdfa4037f051c3d",
    "round13/transfer/paired.npz": "1ad2e5f5a6ec379e2600bf9bc5a596b23739b8b1023b2f3fef9399e6544ee8ca",
}
CLASSES = ["ceiling", "chair", "door", "floor", "sofa", "table", "wall", "window"]
ARMS = ["d18", "s18", "o12"]
PAIRS = {"s18-d18": (1, 0), "o12-s18": (2, 1), "o12-d18": (2, 0)}
SEED, DRAWS = 1234, 10000


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load():
    files = []
    for rel, expected in FILES.items():
        raw = (ROOT/rel).read_bytes()
        require(sha256(raw).hexdigest() == expected, "Changed input "+rel)
        files.append(BytesIO(raw))
    with np.load(files[0], allow_pickle=False) as d, np.load(files[1], allow_pickle=False) as s:
        for k in ("ids", "groups", "gt_sha"):
            require(np.array_equal(d[k], s[k]), "Unpaired "+k)
        ids, groups, labels = d["ids"], d["groups"], d["gt_sha"]
        names = s["arms"].tolist()
        selected = ["legacy18_raw", "c4_index_raw"]
        require(all(names.count(k) == 1 for k in selected), "Raw controls not unique")
        h = np.stack([d["hist"], *[s["hist"][:, names.index(k)] for k in selected]], 1)
    require(h.shape == (373, 3, 8, 8) and h.dtype.kind == "i" and h.min() >= 0
            and np.all(h.sum(-1) == h[:, :1].sum(-1))
            and h[:, 0].sum() == 155096619, "Invalid class supports")
    sizes = h[:, 0].sum((1, 2))
    require(np.all((sizes > 0) & (sizes <= 512*1024)), "Invalid pixel totals")
    cameras, scenes = [], []
    for key, group, gt in zip(ids, groups, labels):
        m = re.fullmatch(r"camera_([a-f0-9]{32})_([A-Za-z]+)_(\d+)_frame_equirectangular_domain_rgb", key)
        require(m and group == "area5_"+m[2]+"_"+m[3] and re.fullmatch(r"[a-f0-9]{64}", gt),
                "Inconsistent view identity")
        cameras.append(m[1])
        scenes.append(m[2])
    unique = [len(set(x)) for x in (ids, cameras, labels, groups, scenes)]
    require(unique == [373, 373, 373, 68, 7], "Repeated view, GT digest or unexpected group")
    return ids, groups, np.asarray(scenes), h.astype(np.int64)


def metrics(h):
    tp = np.diagonal(h, axis1=-2, axis2=-1)
    truth, pred = h.sum(-1), h.sum(-2)
    u = truth+pred-tp
    # Also supports fractional counts under a change in the GT class mixture.
    iou = 100*tp/np.where(u > 0, u, 1.)
    return iou, iou.mean(-1), 100*tp.sum(-1)/truth.sum(-1)


def ci(v):
    return [float(v[0]), *np.quantile(v[1:], [.025, .975]).tolist()]


def delta(x):
    return {key:float(x[a]-x[b]) for key,(a,b) in PAIRS.items()}


def mix(total):
    # Fix each arm's P(predicted label | true label), vary only the true label proportions.
    truth = total[0].sum(1)
    require(truth.min() > 0, "A class is missing globally")
    conditional = total/truth[None, :, None]
    out = []
    for fraction in (0., .5, 1.):
        target = (1-fraction)*truth/truth.sum()+fraction/8
        iou, miou, accuracy = metrics(conditional*target[None, :, None])
        if fraction == 0:
            np.testing.assert_allclose(miou, metrics(total)[1])
        if fraction == 1:
            np.testing.assert_allclose(accuracy, 100*np.diagonal(conditional, axis1=1, axis2=2).mean(1))
        out.append(dict(uniform_fraction=fraction, gt_share=target.tolist(),
                        miou=miou.tolist(), pixel_accuracy=accuracy.tolist(), iou=iou.tolist(),
                        miou_pp=delta(miou), accuracy_pp=delta(accuracy)))
    return out


def class_report(h, pooled, draws, names):
    support = h[:, 0].sum(-1)
    per_group = pooled[:, 0].sum(-1)
    total = h.sum(0)
    y, pred = total[0].sum(-1), total.sum(-2)
    tp = np.diagonal(total, axis1=1, axis2=2)
    fp = pred-tp
    iou, miou, acc = metrics(draws)
    output, overall = {}, {}
    for k, name in enumerate(CLASSES):
        g = per_group[:, k]
        ratio = g/g.sum()
        row = dict(gt=int(y[k]), gt_percent=float(100*y[k]/y.sum()),
                   images=int((support[:, k] > 0).sum()), groups=int((g > 0).sum()),
                   effective_groups=float(1/(ratio @ ratio)),
                   largest_group=str(names[g.argmax()]), largest_group_percent=float(100*ratio.max()),
                   arms={}, contrasts={})
        for j, arm in enumerate(ARMS):
            missed = total[j, k].copy()
            missed[k] = 0
            row["arms"][arm] = dict(pred=int(pred[j,k]), tp=int(tp[j,k]), fp=int(fp[j,k]),
                iou=float(iou[0,j,k]), recall=float(100*tp[j,k]/y[k]),
                precision=float(100*tp[j,k]/pred[j,k]) if pred[j,k] else None,
                largest_confusion=CLASSES[missed.argmax()], confusion_pixels=int(missed.max()))
        for key, (a,b) in PAIRS.items():
            change = iou[:,a,k]-iou[:,b,k]
            dt = int(tp[a,k]-tp[b,k])
            row["contrasts"][key] = dict(iou_pp=ci(change), miou_contribution_pp=float(change[0]/8),
                tp_change=dt, fp_change=int(fp[a,k]-fp[b,k]), accuracy_contribution_pp=float(100*dt/y.sum()))
        output[name] = row
    for key,(a,b) in PAIRS.items():
        difference = miou[:,a]-miou[:,b]
        pix = acc[:,a]-acc[:,b]
        furniture = (iou[:,a,[1,5]]-iou[:,b,[1,5]]).sum(1)/8
        rest = (difference-furniture)*8/6
        for field, value in (("miou_contribution_pp", difference[0]), ("accuracy_contribution_pp", pix[0])):
            np.testing.assert_allclose(sum(r["contrasts"][key][field] for r in output.values()), value)
        overall[key] = dict(miou_pp=ci(difference), accuracy_pp=ci(pix),
                            correct_change=int((tp[a]-tp[b]).sum()),
                            chair_table_contribution_pp=ci(furniture),
                            chair_table_share_percent=float(100*furniture[0]/difference[0]),
                            mean_other_six_iou_pp=ci(rest),
                            sofa_window_mean_pp=ci((iou[:,a,[4,7]]-iou[:,b,[4,7]]).mean(1)))
    return dict(miou=miou[0].tolist(), accuracy=acc[0].tolist(), contrasts=overall,
                chair_table_gt_percent=float(100*y[[1,5]].sum()/y.sum()),
                ceiling_floor_wall_gt_percent=float(100*y[[0,3,6]].sum()/y.sum())), output


def partition(h, groups, scene):
    out = {}
    for kind in sorted(set(scene), key=lambda k:(-int((scene == k).sum()), k)):
        take = scene == kind
        names = np.unique(groups[take])
        data = h[take].sum(0)
        grouped = np.stack([h[groups == n].sum(0) for n in names])
        require(np.array_equal(data, grouped.sum(0)), "Scene crossing")
        iou, mean, acc = metrics(data)
        each = metrics(grouped)[1]
        without = metrics(data-grouped)[1] if len(names) > 1 else None
        changes = {}
        for key,(a,b) in PAIRS.items():
            dif = each[:,a]-each[:,b]
            loo = without[:,a]-without[:,b] if without is not None else None
            changes[key] = dict(positive=int((dif > 0).sum()), negative=int((dif < 0).sum()),
                worst=str(names[dif.argmin()]), worst_pp=float(dif.min()),
                leave_one_range_pp=[float(loo.min()), float(loo.max())] if loo is not None else None,
                class_iou_pp=(iou[a]-iou[b]).tolist())
        out[str(kind)] = dict(views=int(take.sum()), groups=len(names), valid=int(data[0].sum()),
            absent=[CLASSES[i] for i in np.flatnonzero(data[0].sum(1) == 0)],
            miou=mean.tolist(), accuracy=acc.tolist(), miou_pp=delta(mean), contrasts=changes)
    return out


def units(h, names, groups):
    iou, mean, acc = metrics(h)
    out = {}
    for key,(a,b) in PAIRS.items():
        gaps = mean[:,a]-mean[:,b]
        pixels = acc[:,a]-acc[:,b]
        def describe(i):
            new_errors = h[i,a]-h[i,b]
            np.fill_diagonal(new_errors, 0)
            u,v = np.unravel_index(new_errors.argmax(), new_errors.shape)
            return dict(name=str(names[i]), group=str(groups[i]), support=int(h[i,0].sum()),
                miou=mean[i].tolist(), accuracy=acc[i].tolist(), miou_pp=float(gaps[i]),
                accuracy_pp=float(pixels[i]), class_iou_pp=(iou[i,a]-iou[i,b]).tolist(),
                true_pixels=h[i,0].sum(-1).tolist(),
                largest_error_increase=[CLASSES[u], CLASSES[v], int(new_errors[u,v])])
        out[key] = dict(improved=int((gaps>0).sum()), harmed=int((gaps<0).sum()),
            tied=int((gaps==0).sum()), median_pp=float(np.median(gaps)),
            harmed_accuracy=int((pixels<0).sum()), harmed_miou_better_accuracy=int(((gaps<0)&(pixels>0)).sum()),
            worst=describe(gaps.argmin()), lowest_final=describe(mean[:,a].argmin()),
            losses={str(names[t]):float(gaps[t]) for t in np.argsort(gaps) if gaps[t]<0})
    return out


def main():
    ids, groups, scene, h = load()
    names = np.unique(groups)
    pooled = np.stack([h[groups == k].sum(0) for k in names])
    n = len(names)
    w = np.vstack([np.ones(n), np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), DRAWS)])
    draws = (w @ pooled.reshape(n,-1)).reshape(len(w), 3, 8, 8)
    overall, classes = class_report(h, pooled, draws, names)
    left = metrics(h.sum(0)-pooled)[1]
    ranges = {}
    for key,(a,b) in PAIRS.items():
        d = left[:,a]-left[:,b]
        ranges[key] = dict(minimum=[str(names[d.argmin()]), float(d.min())],
                           maximum=[str(names[d.argmax()]), float(d.max())])
    report = dict(files=FILES, arms=ARMS, classes=CLASSES, draws=DRAWS, seed=SEED,
        views=len(ids), name_groups=n, distinct_gt_files=len(ids), valid=int(h[:,0].sum()),
        views_per_group={str(k):int((groups == k).sum()) for k in names},
        overall=overall, by_class=classes, by_scene=partition(h, groups, scene),
        by_view=units(h, ids, groups), by_group=units(pooled, names, names),
        omit_one_ranges_pp=ranges, omitted_group_miou_pp={str(k):delta(v) for k,v in zip(names,left)},
        class_mix=mix(h.sum(0)))
    print(json.dumps(report, ensure_ascii=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
