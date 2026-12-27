"""Optional inference-only reparameterization of the standard semantic decoder.

Call fold_model(engine.model) once AFTER loading/eval, BEFORE casting or compiling.
Only the three affine projections and the pointwise fusion change.  BN, ReLU,
the classifier, and the original feature-map return contract are preserved.
"""
import argparse
import json
from pathlib import Path
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F


def require(cond, why):
    if not cond:
        raise ValueError("Cannot fold decoder: "+why)


class FoldedDecoder(nn.Module):
    def __init__(self, original, layers):
        super().__init__()
        self.paths = nn.ModuleList(layers)
        self.bn = original.linear_fuse.bn
        self.activate = original.linear_fuse.activate
        for key in ("out_proj", "dropout", "linear_pred", "upsample_mode",
                    "in_channels", "out_channels", "num_classes"):
            setattr(self, key, getattr(original, key))

    def forward(self, x):
        if self.training:
            raise RuntimeError("Folded decoder is inference only")
        c1, c2, c3 = x
        size = c1.shape[-2:]
        y = None
        for branch, src in zip(self.paths, (c3, c2, c1)):
            z = branch(src.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            if src.shape[-2:] != size:
                z = F.interpolate(z, size=size, mode=self.upsample_mode,
                                  align_corners=False if self.upsample_mode == "bilinear" else None)
            if y is None:
                y = z
            else:
                y.add_(z)
            del z
        # The directional sums can be BF16 while the saved running statistics
        # remain FP32. Use the same frozen affine map in FP32 in that case.
        if y.dtype != self.bn.running_mean.dtype or self.bn.weight.dtype != self.bn.running_mean.dtype:
            y = F.batch_norm(y.float(), self.bn.running_mean.float(), self.bn.running_var.float(),
                             self.bn.weight.float(), self.bn.bias.float(), False, 0.,
                             self.bn.eps).to(y.dtype)
        else:
            y = self.bn(y)
        features = self.out_proj(self.activate(y))
        return self.linear_pred(self.dropout(features)), features


def nparams(m):
    return sum(p.numel() for p in m.parameters())


@torch.no_grad()
def fold_model(model):
    """Replace decoder in place and return a JSON-ready report. Fail closed."""
    d = model.decoder
    require(type(d).__name__ == "SegFormerHead_adaption", "unexpected decoder or already folded")
    require(not model.training and not any(m.training for m in d.modules()), "call eval() first")
    require(all(p.dtype == torch.float32 for p in d.parameters()), "use FP32 weights")
    require(d.upsample_mode in ("bilinear", "nearest"), "unsupported interpolation")
    fuse = d.linear_fuse
    require(type(fuse).__name__ == "_ConvBNReLU", "need standard 1x1 fusion")
    f = fuse.conv
    require(type(f) is nn.Conv2d and f.kernel_size == f.stride == (1,1)
            and f.padding == (0,0) and f.groups == 1 and f.bias is None,
            "incompatible pointwise fusion")
    projections = [d.linear_c3.proj, d.linear_c2.proj, d.linear_c1.proj]
    dim = f.out_channels
    require(f.in_channels == dim*3 and all(type(m) is nn.Linear
            and m.out_features == dim and m.bias is not None for m in projections),
            "incompatible projection sizes")
    # Accumulate once on CPU in FP64 to avoid TF32 rounding during composition.
    # Interpolation preserves constants, so the sum of biases can sit on C1.
    parts = f.weight[:,:,0,0].cpu().double().chunk(3,dim=1)
    bias = sum(a @ m.bias.cpu().double() for a,m in zip(parts,projections))
    layers = []
    for i,(a,m) in enumerate(zip(parts,projections)):
        layer = nn.Linear(m.in_features, dim, bias=i==2, device="meta")
        layer.weight = nn.Parameter((a @ m.weight.cpu().double()).to(f.weight), requires_grad=False)
        if i==2:
            layer.bias = nn.Parameter(bias.to(f.weight), requires_grad=False)
        layers.append(layer)
    replacement = FoldedDecoder(d,layers).eval()
    side = [64,128,256]
    macs = sum(s*s*m.in_features*dim for s,m in zip(side,projections))
    orig = macs + side[-1]**2*f.in_channels*dim
    info = dict(scope="Projection + standard pointwise fusion MACs per window only",
                conditions="eval; FP32 before folding; interpolation preserves constants; "
                           "no nonlinearities before fusion; validate post-cast numerics",
                inner_dim=dim, input_shapes_chw=[[m.in_features,s,s] for s,m in zip(side,projections)],
                decoder_params_before=nparams(d),decoder_params_after=nparams(replacement),
                model_params_before=nparams(model),macs_before=orig,macs_after=macs,
                concat_elements_removed=side[-1]**2*f.in_channels)
    model.decoder = replacement
    info["model_params_after"] = nparams(model)
    return info


@torch.no_grad()
def smoke(device):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/
                          "third_party/effective_omnisam/model/modules"))
    from decoder_sam import SegFormerHead_adaption
    torch.manual_seed(1234)
    model = nn.Module()
    model.decoder = SegFormerHead_adaption(num_classes=13)
    model.to(device).eval()
    x = [torch.randn(1,c,s,s,device=device) for c,s in [(32,256),(64,128),(256,64)]]
    expected = model.decoder(x)
    info = fold_model(model)
    got = model.decoder(x)
    info["max_abs_logit_feature"] = [float((a-b).abs().max()) for a,b in zip(expected,got)]
    print(json.dumps(info,indent=2),flush=True)
    for a,b in zip(expected,got):
        torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-5)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--device",default="cpu")
    options=parser.parse_args()
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    smoke(options.device)
