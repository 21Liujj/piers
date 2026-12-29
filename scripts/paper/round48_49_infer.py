"""Label-free CVRG-Pano transfer using the frozen R44–46 online policies."""
import numpy as np
from PIL import Image

import round44_cost as cost
import round45_demand as demand
import round46_propagate as propagate
from round44_joint import Outdoor, corrected, oof, require

SHIFTS = oof.residual.SHIFTS
GROUPS = {
    "d12": ["000", "100", "001", "101"],
    "d18": ["D18", "D18T"],
    "s12": ["010", "110", "011", "111", *demand.ARMS[2:], "robust", "full_half",
            *("full_" + name for name in SHIFTS)],
}
ROWS = (2 * np.arange(832) + 1) * 400 // (2 * 832)
COLS = (2 * np.arange(1664) + 1) * 2048 // (2 * 1664)


def canonical(rgb):
    """Keep the full ERP. Exactly 13 native columns occupy 16 canonical columns."""
    require(rgb.shape == (832, 1664, 3) and rgb.dtype == np.uint8, "Expected native CVRG RGB")
    padded = np.pad(rgb, ((0, 0), (13, 13), (0, 0)), mode="wrap")
    resized = Image.fromarray(padded).resize((2080, 400), Image.Resampling.BICUBIC)
    return np.asarray(resized)[:, 16:-16].copy()


def native(mask):
    """Nearest canonical cell at each native pixel center; never resize ground truth."""
    require(mask.shape == (400, 2048) and mask.dtype == np.uint8, "Expected canonical uint8 mask")
    return mask[ROWS[:, None], COLS]


def selftest():
    """Check pixel centers and meridian handling without opening any dataset."""
    rng = np.random.default_rng(1234)
    rgb = rng.integers(256, size=(832, 1664, 3), dtype=np.uint8)
    image = canonical(rgb)
    mask = rng.integers(13, size=(400, 2048), dtype=np.uint8)
    labels = native(mask)
    y = np.floor((np.arange(832) + .5) * 400 / 832).astype(int)
    x = np.floor((np.arange(1664) + .5) * 2048 / 1664).astype(int)
    require(np.array_equal(labels, mask[np.ix_(y, x)]) and image.shape == (400, 2048, 3),
            "Native center mapping")
    for shift, mapped in ((13, 16), (832, 1024)):
        require(np.array_equal(canonical(np.roll(rgb, shift, 1)), np.roll(image, mapped, 1)),
                "Periodic RGB resampling")
        require(np.array_equal(native(np.roll(mask, mapped, 1)), np.roll(labels, shift, 1)),
                "Periodic label projection")
    return True


def make(group, with_text=True):
    """One vision model per worker; timed vision-only arms do not load CLIP."""
    require(group in GROUPS, "Unknown visual group")
    model = Outdoor(group)
    with model.t.no_grad():
        text = cost.OnlineText(model.t) if with_text else None
    return model, text


def _low_budget(torch, text, logits, rgb, key, fit, masks, check):
    """Request three separate 40-view batches. Never read the full text grid."""
    raw = masks["011"]
    possible = demand.possible(torch, logits, fit)
    counts = demand.cell_counts(possible)
    bound = possible.cpu().numpy()
    choices = {name: demand.select(key, name, counts) for name in demand.POLICIES}
    diag = dict(counts=counts.tolist(), columns={name: cols.tolist() for name, cols in choices.items()})
    for policy, columns in choices.items():
        inside = demand.write_mask(columns)
        if policy == "active":
            word, anchors = propagate.encode(torch, text, rgb, columns)
            if check:
                reference = demand.encode(torch, text, rgb, columns, check=True)
                require(torch.equal(reference, word), "R45/R46 text mismatch")
                del reference
        else:
            word = demand.encode(torch, text, rgb, columns, check=check)
        spread = corrected(logits, word, fit)[1]
        require(not ((spread != raw) & ~bound).any(), "Edit outside R45 bound")
        masks[policy] = np.where(inside, spread, raw)
        if policy != "low":
            masks[policy + "_spread"] = spread
        if policy == "active":
            for offset, name in enumerate(SHIFTS, 1):
                shifted = corrected(logits, word.roll(-offset, 2), fit)[1]
                require(not ((shifted != raw) & ~bound).any(), "Word shift outside R45 bound")
                masks[name] = np.where(inside, shifted, raw)
            pixels = np.flatnonzero((raw != spread) & ~inside)
            src, dst = raw.ravel()[pixels].astype(int), spread.ravel()[pixels].astype(int)
            decision = propagate.certificate(torch, logits, word, anchors, columns, pixels,
                                             src, dst, fit, audit=check)
            accepted = decision[0] if check else decision
            robust = masks["active"].copy()
            robust.ravel()[pixels[accepted]] = dst[accepted]
            masks["robust"] = robust
            diag.update(proposals=len(pixels), robust=int(accepted.sum()))
        del word
    return diag


def predict(model, text, group, rgb, key, fit, check=False):
    """Produce coupled canonical decisions, sharing only identical forward passes."""
    require(model.arm == group and text is not None, "Wrong worker group or missing text model")
    torch = model.t
    masks, diag = {}, {}
    with torch.no_grad():
        image = canonical(rgb)
        full = text.encode(torch, image)
        pairs = [("D18", "D18T")] if group == "d18" else (
            [("010", "110"), ("011", "111")] if group == "s12" else [("000", "100"), ("001", "101")])
        for off, on in pairs:
            scores = cost.visual_scores(model, image, off)
            require(bool(torch.isfinite(scores).all() & (scores.sum(0).min() > 0)), "Invalid visual posterior")
            logits = cost.quantize(scores)
            del scores
            masks[off], masks[on] = corrected(logits, full, fit)
            if off == "011":
                masks["full_half"] = corrected(logits, full.roll(1024, 1), fit)[1]
                for offset, name in enumerate(SHIFTS, 1):
                    masks["full_" + name] = corrected(logits, full.roll(-offset, 2), fit)[1]
                del full
                diag = _low_budget(torch, text, logits, image, key, fit, masks, check)
                active = demand.write_mask(np.asarray(diag["columns"]["active"]))
                masks["full_active"] = np.where(active, masks["111"], masks["011"])
            del logits
    require(set(masks) == set(GROUPS[group]), "Missing or extra policies")
    return {name: masks[name] for name in GROUPS[group]}, diag


def timed(model, text, rgb, key, fit, arm):
    """One uncached deployment call, from decoded native RGB to native CPU labels."""
    require(arm in GROUPS[model.arm] and (arm in cost.MAIN or arm in
            ("active", "uniform", "active_spread", "robust")), "Unknown timing arm")
    require((text is not None) == (arm.startswith("1") or arm == "D18T" or arm not in cost.MAIN),
            "Wrong resident models")
    with model.t.no_grad():
        image = canonical(rgb)
        if arm in cost.MAIN:
            mask = cost.infer(model, text, arm, image, fit)
        elif arm == "robust":
            mask = propagate.infer(model, text, image, key, fit)
        else:
            mask = demand.infer(model, text, image, key, fit, arm)
        return native(mask)
