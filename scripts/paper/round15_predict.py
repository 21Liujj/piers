"""Run a visual-only FP32 SPAN8 control or the support-limited I2 + I3 path."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from round13_indoor import W, H, ROOT, STAGE1, LORA, require, digest
from round14_predict import visual_only
from round15_ablate import ARMS, TOKENS, conventional, create, segment


def infer(opt):
    sys.path.insert(0, str(ROOT / "scripts/piers"))
    import torch
    from indoor_matched_semantic import IndoorSemanticEngine
    require(digest(opt.weights) == STAGE1, "Expected SPAN8 Stage 1 weights")
    require(opt.output.suffix.lower() == ".png" and not opt.output.exists(), "Choose a new PNG")
    with Image.open(opt.image) as image:
        require(image.size == (W, H), "Expected 1024 x 512 RGB panorama")
        rgb = np.asarray(image.convert("RGB"))
    name = opt.arm
    ring = name.endswith("12")
    if ring:
        model = create(name, opt.weights)
        engine = model.engine
    else:
        engine = IndoorSemanticEngine(opt.weights, "dense" if name == "d18_both" else "i2", 0)
    require(engine.lora_sha256 == LORA and not engine.model.training, "Unexpected checkpoint mode")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        if ring:
            y = segment(model, name, rgb)
            before_peak = 0
        else:
            y, stats = conventional(engine, name, opt.image, torch)
            before_peak = stats["forward_peak"]
    torch.cuda.synchronize()
    peak = max(before_peak, torch.cuda.max_memory_allocated())
    require(y.shape == (H, W) and y.dtype == np.uint8 and y.max() < 8, "Invalid output")
    require(sum(engine.trace) == TOKENS[name] and not engine.audit["fallbacks"], "Attention trace")
    opt.output.parent.mkdir(exist_ok=True, parents=True)
    with opt.output.open("xb") as f:
        Image.fromarray(y).save(f, format="PNG")
    with Image.open(opt.output) as f:
        require(np.array_equal(np.asarray(f), y), "PNG round trip")
    return dict(arm=name, i1=False, head="raw", tokens=sum(engine.trace), peak_mib=peak/2**20,
                sha=sha256(y.tobytes()).hexdigest(), image_sha=digest(opt.image))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "image", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--arm", choices=ARMS, default="paired12")
    args = p.parse_args()
    with redirect_stdout(sys.stderr), visual_only(True):
        result = infer(args)
    print(json.dumps(result, allow_nan=False))
