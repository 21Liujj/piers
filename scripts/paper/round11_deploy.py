r"""Run one R11 BF16 semantic stream using only its packed state_dict.

Example (run from repository root):
    python scripts/paper/round11_deploy.py --weights semantic_bf.pt \
        --image pano.png --output classes.png --windows 10
    python scripts/paper/round11_deploy.py --weights semantic_bf.pt \
        --export-compact semantic_bf_compact.pt
    python scripts/paper/round11_deploy.py --weights semantic_bf_compact.pt \
        --compact --sha256 <exported-sha256> --image pano.png --output compact.png

Use --verify-npz runs/round11/lite/<key>.npz to check exact label agreement.
Default digest comes from results/round11/lite_probe_bf/probe.json. A different
trusted export needs an explicit --sha256. No original SAM2 or OmniSAM file,
training labels, or archived per-image data are loaded for ordinary inference.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import numpy as np
from PIL import Image
from round11_active import ROOT, read, require
from round11_lite import Stream, architecture, count

PROBE=ROOT/"results/round11/lite_probe_bf/probe.json"
CONFIG="configs/sam2.1/sam2.1_hiera_s.yaml"


def file_sha(path):
    h=sha256()
    with path.open("rb") as source:
        for block in iter(lambda:source.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def compact_decoder(torch,model):
    # LoRA_Sam.forward calls SAM2Base.forward_image. Its only mask-decoder
    # dependencies are the two high-resolution feature projections.
    sam=model.sam_model
    require(sam is model.encoder.sam and sam is model.memory_bank.sam_model and
            sam.memory_encoder is model.memory_bank.mask_encoder and sam.use_high_res_features_in_sam,
            "Unexpected SAM2 sharing or feature path")
    d=sam.sam_mask_decoder
    keep=torch.nn.Module()
    keep.conv_s0,keep.conv_s1=d.conv_s0,d.conv_s1
    require(all(isinstance(m,torch.nn.Conv2d) for m in (keep.conv_s0,keep.conv_s1)),
            "Unexpected high-resolution projection")
    sam.sam_mask_decoder=keep
    del sam.sam_prompt_encoder
    del sam.obj_ptr_proj
    for name in model.state_dict():
        require(".sam_prompt_encoder." not in name and ".obj_ptr_proj." not in name
                and (".sam_mask_decoder." not in name or ".sam_mask_decoder.conv_s0." in name
                     or ".sam_mask_decoder.conv_s1." in name),"Unremoved branch "+name)


def load_cpu(weights,expected,compact):
    require(re.fullmatch("[0-9a-fA-F]{64}",expected),"Expected a trusted SHA-256 hex digest")
    require(file_sha(weights)==expected.lower(),"Packed BF16 checkpoint hash mismatch")
    sys.path.insert(0,str(ROOT/"experiments/paper20261109/runtime"))
    import run_i3_semantic as runtime
    torch=runtime.torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    runtime.cv2.setNumThreads(0)
    runtime.v.setup_seed(1234)
    torch.backends.cudnn.benchmark=False
    # build_sam_model and verify_i2 require the old checkpoints. Neither is used.
    sam=runtime.v.build_sam2(CONFIG,None,device=torch.device("cpu"))
    model=runtime.v.OmniSAM_adapt(sam,num_classes=13,num_maskmem=9)
    if compact:
        compact_decoder(torch,model)
    state=torch.load(weights,map_location="cpu",weights_only=True)
    model.load_state_dict(state,strict=True,assign=True)
    require(all(p.dtype==torch.bfloat16 for p in model.parameters()),"Expected BF16 parameters")
    return torch,model.eval()


def export_compact(torch,model,path):
    before=architecture(model)
    compact_decoder(torch,model)
    model.eval()
    after=architecture(model)
    removed=before["parameters"]-after["parameters"]
    require(removed>0,"No parameter savings")
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as target:
        torch.save(model.state_dict(),target)
    return dict(sha256=file_sha(path),file_bytes=path.stat().st_size,removed_parameters=removed,
                before=before,after=after)


class PackedStream(Stream):
    """Same crop, retrieval, fusion, precision and rounding path as Stream."""
    def __init__(self,torch,model):
        from i1_runtime import install_fixed_memory
        self.t=torch
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"Need BF16 CUDA")
        self.model=model.cuda().eval()
        audit=install_fixed_memory(self.model,overrides=dict(mode="class_aware"))
        self.engine=SimpleNamespace(model=self.model,torch=torch,audit=audit,
            mean=torch.tensor([.485,.456,.406])[:,None,None],
            std=torch.tensor([.229,.224,.225])[:,None,None])
        self.bank=self.model.memory_bank
        retriever=self.bank.sparse_retriever
        self.original=retriever.retrieve
        retriever.retrieve=self.retrieve
        self.bank.sam_model.memory_attention.register_forward_pre_hook(self.observe,with_kwargs=True)
        self.rows=torch.arange(400,device="cuda")*1024//400
        self.columns=torch.arange(1024,device="cuda")
        self.weights=torch.sin((torch.arange(512,device="cuda")+.5)*(np.pi/512)).square()
        self.precision="bf"


def deploy(opt):
    require(not opt.compact or (opt.sha256 and not opt.export_compact),
            "--compact needs --sha256 and cannot be combined with --export-compact")
    require((opt.image and opt.output) or
            (opt.export_compact and not opt.image and not opt.output and not opt.verify_npz),
            "Specify --image and --output together, or export only")
    if opt.image:
        require(opt.output.suffix.lower()==".png" and not opt.output.exists(),"Choose an unused PNG path")
        with Image.open(opt.image) as image:
            require(image.size==(2048,400),"Expected a 2048x400 panorama")
    expected=opt.sha256 if opt.sha256 is not None else read(PROBE)["reduced"]["sha"]
    torch,model=load_cpu(opt.weights,expected,opt.compact)
    if opt.export_compact:
        require(opt.export_compact.suffix.lower()==".pt","Choose a new .pt file")
        export=export_compact(torch,model,opt.export_compact)
        print(json.dumps(dict(source_sha256=expected.lower(),compact=export)),flush=True)
        if not opt.image:
            return
        expected=export["sha256"]
    obj=PackedStream(torch,model)
    pred=obj.run(opt.image,opt.windows)
    require(pred.shape==(400,2048) and pred.dtype==np.uint8 and pred.max()<13,"Invalid output")
    arm="bf"+str(opt.windows)
    report=dict(arm=arm,sha256=expected.lower(),compact=bool(opt.compact or opt.export_compact),
                architecture=architecture(obj.model),
                image_sha256=file_sha(opt.image),tokens=count(opt.windows),
                label_histogram=np.bincount(pred.ravel(),minlength=13).tolist())
    if opt.verify_npz:
        with np.load(opt.verify_npz,allow_pickle=False) as z:
            ref=z[arm]
        require(ref.shape==pred.shape and ref.dtype==pred.dtype,"Reference shape or dtype mismatch")
        difference=int(np.count_nonzero(ref!=pred))
        require(difference==0,f"{arm}: {difference} pixels differ from supplied reference")
        report["reference_sha256"]=file_sha(opt.verify_npz)
        report["different_pixels"]=difference
    opt.output.parent.mkdir(exist_ok=True,parents=True)
    with opt.output.open("xb") as dest:
        Image.fromarray(pred).save(dest,format="PNG")
    with Image.open(opt.output) as check:
        require(check.mode=="L" and np.array_equal(np.asarray(check),pred),"PNG roundtrip failed")
    report["png_sha256"]=file_sha(opt.output)
    print(json.dumps(report,allow_nan=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights",type=Path,required=True,help="Packed semantic_bf.pt state_dict")
    p.add_argument("--image","--input",type=Path,help="2048x400 RGB panorama")
    p.add_argument("--output",type=Path,help="New uint8 class PNG, IDs 0 to 12")
    p.add_argument("--compact",action="store_true",help="Load compact semantic-only weights")
    p.add_argument("--export-compact",type=Path,help="Write a new compact .pt from the packed BF16 weights")
    p.add_argument("--windows",type=int,choices=[8,10,12,18],default=10)
    p.add_argument("--sha256",help="Trusted SHA-256 override for the packed weights")
    p.add_argument("--verify-npz","--npz",type=Path,help="Optional R11 lite per-image NPZ")
    deploy(p.parse_args())
