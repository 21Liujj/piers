"""Predict one 1024x512 SPAN8 panorama. The default path is visual only, without calibration."""
import argparse
from contextlib import contextmanager, redirect_stdout
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

from round13_indoor import ROOT, LORA, STAGE1, W, H, digest, read, require, trace


@contextmanager
def visual_only(enabled):
    """Make optional text packages unavailable for the entire visual invocation."""
    optional = ("cv2", "transformers", "groundingdino", "grounded_sam2",
                "piers_ljj.text.grounded_adapter")
    if not enabled:
        yield
        return
    require(all(sys.modules.get(k) is None for k in optional), "Run visual-only in a clean process")
    missing = [k for k in optional if k not in sys.modules]
    try:
        for k in missing:
            sys.modules[k] = None
        yield
    finally:
        for k in missing:
            sys.modules.pop(k, None)


def macro_params():
    path = ROOT / "results/round13/transfer/model.json"
    if not path.is_file():
        path = ROOT / "runs/round13/transfer/model.json"
    return read(path)["params"]


def legacy_macro(prob, params):
    """Apply the legacy18 head to the FP32 legacy merge, preserving all eight channels."""
    from round13_transfer_score import design, encode
    x = encode(prob.reshape(8, -1).T.copy())
    z = x * np.float32(params["beta"]) + design(x) @ np.asarray(params["affine"], np.float32)
    z += np.asarray(params["macro"], np.float32)
    y = z.argmax(1).astype(np.uint8).reshape(H, W)
    z -= z.max(1, keepdims=True)
    np.exp(z, out=z)
    z /= z.sum(1, keepdims=True)
    return np.ascontiguousarray(z.T.reshape(8, H, W)), y


def dense_c4(engine, torch, fast):
    # IndoorSemanticEngine(..., "dense", 0) invokes install_dense_memory, which
    # disables retrieval and fails on any accidental call to the sparse selector.
    # Only use the C4 aggregation loop. No sparse hooks or indexed rotations.
    model = fast.__new__(fast)
    model.t, model.engine = torch, engine
    model.bank = engine.model.memory_bank
    model.col = torch.arange(H, device="cuda")
    model.taper = torch.sin((model.col + .5) * (np.pi / H)).square()
    return model


def raw_ids(prob):
    return prob.argmax(0).byte().cpu().numpy()


def export(prob):
    return prob.cpu().numpy(), raw_ids(prob)


def run(args):
    sys.path.insert(0, str(ROOT/"scripts/piers"))
    import torch
    from indoor_matched_semantic import IndoorSemanticEngine
    from round13_fast import Fast
    sparse, ring = args.i2 == "on", args.i3 == "on"
    text, macro = args.i1 != "off", args.head == "macro"
    arm = ("o12" if sparse else "d12") if ring else ("s18" if sparse else "d18")
    require(args.output.suffix.lower() == ".png" and not args.output.exists(), "Choose a new PNG")
    require(digest(args.weights) == STAGE1, "Expected SPAN8 stage one")
    require(not text or (args.dino and args.sam), "Supply --dino and --sam when enabling I1")
    params = macro_params() if macro else None
    head_source = ("c4_index" if ring else "legacy18") if macro else None
    if arm == "o12":
        model = Fast(args.weights)
        engine = model.engine
        if not text:
            if macro:
                model.setup(params)
            else:
                # Stream the raw GPU argmax without a posterior transfer or secondary head.
                model.heads = {"raw": raw_ids}
        else:
            model.head = None
    else:
        engine = IndoorSemanticEngine(args.weights, "i2" if sparse else "dense", 0)
        if ring:
            model = dense_c4(engine, torch, Fast)
            model.head = export if (text or macro) else raw_ids
        else:
            from round14_live import legacy
    require(engine.checkpoint_sha256 == STAGE1 and engine.lora_sha256 == LORA, "Semantic weights")
    backend = None
    if text:
        from round14_live import detector, generate
        from round14_fuse import prepare14, apply14, choose14
        cfg = prepare14()
        backend = detector(args)
    if ring and macro and (text or not sparse):
        from round14_fuse import posterior14, param14
        param14()
    cuda = torch.cuda
    cuda.synchronize()
    cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with Image.open(args.image) as im:
        require(im.size == (W, H), "Native 1024x512 panorama required")
        rgb = np.asarray(im.convert("RGB"))
    classes, encodes, boxes = [], 0, 0
    with torch.no_grad():
        if arm == "o12" and not text:
            y = model.segment(rgb, "gpu_" + args.head)
        elif ring:
            if sparse:
                p, y, _ = model.export(rgb, "c4_index")
            elif text or macro:
                p, y = model.circular(rgb, "c4")
            else:
                y = model.circular(rgb, "c4")
            if macro:
                p, y = posterior14(p, y, True)
        else:
            p, y = legacy(engine, rgb)
            if macro:
                p, y = legacy_macro(p, params["legacy18"])
        if text:
            top2 = args.i1 == "top2"
            classes = choose14(p, y, top2)
            meta, masks, encodes = generate(backend, rgb, args.image.stem, classes)
            boxes = len(masks)
            y = apply14(cfg, meta, masks, p, y, top2)
    cuda.synchronize()
    elapsed = 1000 * (time.perf_counter() - start)
    peak = cuda.max_memory_allocated() / 2**20
    expected = [k * (1 if sparse else 16) for k in trace("c4" if ring else "legacy18")]
    require(engine.trace == expected and not engine.audit["fallbacks"], "Unexpected memory reads")
    require(y.shape == (H, W) and y.dtype == np.uint8 and y.max() < 8, "Output classes")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        Image.fromarray(y).save(f, format="PNG")
    with Image.open(args.output) as check:
        require(np.array_equal(np.asarray(check), y), "PNG round trip")
    return dict(arm=arm, i1=args.i1, i2=args.i2, i3=args.i3, head=args.head,
                head_source=head_source, borrowed_head=bool(macro and not sparse),
                limitation="Dense path borrows a sparse-path calibrator." if macro and not sparse else "",
                backend_loaded=backend is not None, indexed=ring and sparse,
                calls=12 if ring else 18, tokens=sum(expected), peak_tokens=max(expected),
                classes=classes, dino=4*len(classes), sam=encodes, boxes=boxes,
                allocated_mib=peak, elapsed_ms=elapsed, image_sha=digest(args.image),
                sha=sha256(y.tobytes()).hexdigest(), output=str(args.output),
                scope="One synchronized image through CPU class IDs. Excludes model load and PNG write.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--i1", choices=("off", "full", "top2"), default="off")
    parser.add_argument("--i2", choices=("on", "off"), default="on")
    parser.add_argument("--i3", choices=("on", "off"), default="on")
    parser.add_argument("--head", choices=("raw", "macro"), default="raw")
    for name in ("weights", "image", "output", "dino", "sam"):
        parser.add_argument("--" + name, type=Path, required=name in ("weights", "image", "output"))
    options = parser.parse_args()
    with redirect_stdout(sys.stderr), visual_only(options.i1 == "off"):
        report = run(options)
    print(json.dumps(report, allow_nan=False))
