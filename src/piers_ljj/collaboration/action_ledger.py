"""Single-query conflicts and offline action accounting for the I1 pilot."""
from dataclasses import dataclass

import cv2
import numpy as np

from piers_ljj.geometry.coords import clip_box


@dataclass
class Actions:
    base: np.ndarray
    masks: np.ndarray
    replace: np.ndarray
    add: np.ndarray
    regions: np.ndarray
    quality: np.ndarray
    region_quality: np.ndarray
    views: np.ndarray
    competing: int


def components(mask: np.ndarray, wrap: bool) -> np.ndarray:
    """Four-neighbour components with optional left/right adjacency only."""
    n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    if not wrap:
        return labels
    parent = np.arange(n, dtype=np.int32)

    def root(i):
        while i != parent[i]:
            i = parent[i]
        return i

    for row in np.flatnonzero(mask[:, 0] & mask[:, -1]):
        left, right = root(labels[row, 0]), root(labels[row, -1])
        parent[right] = left
    for i in np.flatnonzero(parent != np.arange(n)):
        parent[i] = root(i)
    return parent[labels]


def build_actions(base, meta, masks, *, wrap, roi) -> Actions:
    """No labels or correctness scores are used to construct the action space."""
    height, width = base.shape
    if masks.shape != (len(meta["candidates"]), height, width) or masks.dtype != bool:
        raise ValueError("Candidate count, geometry or mask type mismatch")
    if roi.shape != base.shape or roi.dtype != bool or not np.isin(base, range(13)).all():
        raise ValueError("Invalid ROI or semantic labels")
    fovs = {v["view_id"]: v for v in meta["fovs"]}
    queries = {q["query_id"]: q["ontology"] for q in meta["queries"]}
    union = np.zeros((13, height, width), bool)
    boxes = np.zeros_like(union)
    quality = np.zeros(base.shape, np.float32)
    support = np.zeros(base.shape, np.uint8)
    physical = {}
    for index, c in enumerate(meta["candidates"]):
        if c["mask_index"] != index:
            raise ValueError("Invalid candidate order")
        ontology = queries[c["query_id"]]
        cls = ontology["map13"]
        if cls is None:
            continue
        if cls not in range(13) or (ontology["relation"] == "exact") != (cls < 11):
            raise ValueError("Expected the source-13 query bank")
        v = fovs[c["fov_id"]]
        x, y, w, h = (v[k] for k in ("x_start", "y_start", "win_w", "win_h"))
        if not (0 < w <= width and 0 <= y < y+h <= height and (wrap or 0 <= x <= width-w)):
            raise ValueError("Invalid FoV geometry")
        key = (x % width, y, w, h)
        if key not in physical:
            valid = np.zeros_like(roi)
            valid[y:y+h, (x + np.arange(w)) % width] = True
            physical[key] = (valid, np.zeros_like(roi))
        valid, seen = physical[key]
        mask = masks[index] & valid
        union[cls] |= mask
        if cls >= 11:
            continue
        seen |= mask
        score = float(c["sam_quality"]) * float(c["detector_score"])
        if not np.isfinite(score):
            raise ValueError("Nonfinite text quality")
        np.maximum(quality, score, out=quality, where=mask)
        box = clip_box(c["local_box"], w, h)
        if box is not None:
            x0, y0, x1, y1 = box
            cols = (x + np.arange(int(np.floor(x0)), int(np.ceil(x1)))) % width
            boxes[cls, y+int(np.floor(y0)):y+int(np.ceil(y1)), cols] = True
    for _, seen in physical.values():
        support += seen

    # A coarse positive blocks a competing edit but cannot itself propose an edit.
    count = union.sum(0)
    proposed = union.argmax(0)
    conflict = roi & (count == 1) & (proposed < 11) & (base != proposed)
    replace = np.where(conflict, proposed, 255).astype(np.uint8)
    in_box = np.take_along_axis(boxes, base[None], axis=0)[0]
    add = roi & (count == 0) & (base < 11) & in_box
    regions = np.zeros(base.shape, np.int32)
    # a == b denotes a possible text addition, not a semantic replacement.
    code = 13 * base.astype(np.int32) + np.where(add, base, replace)
    active = conflict | add
    offset = 0
    for key in np.unique(code[active]):
        yy, xx = np.nonzero(active & (code == key))
        y0, y1 = yy.min(), yy.max()+1
        x0, x1 = xx.min(), xx.max()+1
        patch = np.zeros((y1-y0, x1-x0), bool)
        patch[yy-y0, xx-x0] = True
        ids = components(patch, wrap and x1-x0 == width)[yy-y0, xx-x0]
        regions[yy, xx] = ids + offset
        offset += int(ids.max())
    sizes = np.bincount(regions.ravel())
    sums = np.bincount(regions.ravel(), weights=quality.ravel())
    means = sums / np.maximum(sizes, 1)
    return Actions(base, union[:11], replace, add, regions, quality, means, support,
                   int((roi & (count > 1)).sum()))


def counts(corrected, harmed, other) -> dict:
    c, h, o = int(corrected), int(harmed), int(other)
    m = c + h + o
    return dict(C=c, H=h, O=o, M=m, G=c-h, risk=h/m if m else None)


def transitions(before, after, gt, valid) -> dict:
    changed = (before != after) & valid
    c = np.count_nonzero(changed & (after == gt))
    h = np.count_nonzero(changed & (before == gt))
    return counts(c, h, np.count_nonzero(changed)-c-h)


def partition_old(actions: Actions, old, gt) -> dict:
    """Account for each effective old edit exactly once, including rejected overlaps."""
    base = actions.base
    changed = (old != base) & (gt != 255)
    common = changed & (actions.replace == old)
    exact = changed & (old < 11) & ~common
    overlap = actions.masks.sum(0) > 1
    return {
        "coarse_destination": transitions(base, old, gt, changed & (old >= 11)),
        "common": transitions(base, old, gt, common),
        "multiple_exact": transitions(base, old, gt, exact & overlap),
        "remaining": transitions(base, old, gt, exact & ~overlap),
    }


def score_actions(actions: Actions, old, gt, *, seed: int):
    """Score only after decisions are frozen. Matched budgets exclude void pixels."""
    if (old.shape != gt.shape or gt.shape != actions.base.shape
            or not np.isin(old, range(13)).all() or not np.isin(gt, [*range(13), 255]).all()):
        raise ValueError("Invalid scoring geometry or GT")
    base, replace, regions = actions.base, actions.replace, actions.regions
    valid = gt != 255
    active = (regions > 0) & valid
    ids = regions[active]
    a = np.where(actions.add[active], base[active], replace[active])
    b = base[active]
    y = gt[active]
    gain = (a == y).astype(np.int8) - ((b == y) & (a != b)).astype(np.int8)
    adopted = (a != b) & (old[active] == a)
    sizes = np.bincount(ids)
    c = np.bincount(ids[gain == 1], minlength=len(sizes))
    h = np.bincount(ids[gain == -1], minlength=len(sizes))
    used = np.bincount(ids[adopted], minlength=len(sizes))
    keys, first = np.unique(ids, return_index=True)
    rows = []
    for k, i in zip(keys, first):
        addition = a[i] == b[i]
        correct, harm, other = c[k], h[k], sizes[k]-c[k]-h[k]
        text = counts(correct, other, 0) if addition else counts(harm+other, correct, 0)
        rows.append((int(k), int(b[i]), int(a[i]), "add" if addition else "delete",
                     int(sizes[k]), int(used[k]), 0 if addition else int(correct),
                     int(harm), 0 if addition else int(other), text["C"], text["H"]))

    select = a != b
    idx = ids[select]
    gains = gain[select]
    quality = actions.quality[active][select]
    views = actions.views[active][select]
    mean = actions.region_quality[idx]
    budget = int(adopted.sum())
    ranking = {
        "random": np.random.default_rng(seed).permutation(len(idx)),
        "quality": np.argsort(-quality, kind="stable"),
        "support_then_quality": np.lexsort((-quality, -views.astype(int))),
        "region_quality": np.lexsort((idx, -mean)),
        "pixel_oracle": np.argsort(-gains, kind="stable"),
    }

    def evaluate(values):
        return counts((values == 1).sum(), (values == -1).sum(), (values == 0).sum())

    matched = {"old_common": evaluate(gain[adopted])}
    for name, order in ranking.items():
        matched[name] = evaluate(gains[order[:budget]])
    hard_ids = keys[a[first] != b[first]]
    group_net = (c-h)[hard_ids]
    areas = sizes[hard_ids]
    order = np.argsort(-group_net / areas, kind="stable")
    # Fractional knapsack relaxes the indivisible-region constraint at a fixed budget.
    consumed = np.cumsum(areas[order]) - areas[order]
    fraction = np.clip((budget - consumed) / areas[order], 0, 1)
    summary = {
        "valid_pixels": int(valid.sum()),
        "competing_before_void_filter": actions.competing,
        "unscored_void_actions": int(((regions > 0) & ~valid).sum()),
        "all_hard": evaluate(gains),
        "all_text_delete": counts((gains != 1).sum(), (gains == 1).sum(), 0),
        "all_text_add": counts((gain[~select] == 1).sum(), (gain[~select] == 0).sum(), 0),
        "region_oracle_unlimited_G": int(group_net.clip(min=0).sum()),
        "fractional_region_upper_matched_G": float(fraction @ group_net[order]),
        "pixel_oracle_unlimited_G": int((gains == 1).sum()),
        "matched_valid": matched,
    }
    return summary, rows
