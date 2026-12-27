"""Position counterfactuals at fixed Q, K, V. No ground truth used in this stage."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
from round9_verify import np, check, digest, read, TOKENS

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/round11/link"
REF = ROOT / "runs/round9/i2_rope"
FIELDS = ["span", "tv", "tv_bound", "output_norm", "radius_twice", "output_scaled",
          "cauchy_scaled", "joint_bound_scaled", "changed_key"]
MAPS = ["tv", "output_scaled", "output_norm", "cauchy_scaled"]


def describe(torch, q, k0, k1, values):
    # Reuse exactly the R10 query sites and FP32 logit convention.
    ix = torch.arange(4, 64, 8, device=q.device)
    idx = (64*ix[:, None]+ix[None]).flatten()
    sub = q.index_select(-2, idx).float()/q.shape[-1]**.5
    a, b = (sub @ k.float().transpose(-1,-2) for k in (k0,k1))
    span = (b-a).amax(-1)-(b-a).amin(-1)
    p, r = a.softmax(-1).double(), b.softmax(-1).double()
    delta = r-p
    tv = .5*delta.abs().sum(-1)
    # Measure the weighted value sum BEFORE output projection or residual.
    v = values.double()
    mag2 = (v-v.mean(-2, keepdim=True)).square().sum(-1)
    diameter_bound = 2*mag2.amax(-1, keepdim=True).sqrt()
    distance = (delta @ v).norm(dim=-1)
    chi = (delta.square()/(p+r).clamp_min(1e-300)).sum(-1)
    moment = ((p+r) @ mag2.unsqueeze(-1)).squeeze(-1)
    cauchy = (chi*moment).sqrt()
    scaled, alt = (x/diameter_bound.clamp_min(1e-12) for x in (distance, cauchy))
    return torch.stack([span.double(), tv, (span.double()/4).tanh(), distance,
                        diameter_bound.expand_as(tv), scaled, alt, torch.minimum(alt,tv),
                        (a.argmax(-1)!=b.argmax(-1)).double()],-1)


def spatial(x):
    # Three 64-column cells per stride. The first patch in each direction
    # has no memory and is therefore absent from the counterfactual maps.
    grid = np.zeros((8,32,len(MAPS)), float)
    visits = np.zeros(32, int)
    v = x.mean(1).reshape(16,8,8,len(FIELDS))[..., [FIELDS.index(s) for s in MAPS]]
    for j, patch in enumerate([*range(1,9), *range(7,-1,-1)]):
        sl = slice(3*patch, 3*patch+8)
        grid[:,sl] += v[j]
        visits[sl] += 1
    check(visits.min()>0 and visits.sum()==128, "Uncovered cell")
    return (grid/visits[None,:,None]).transpose(2,0,1)


def worker(job):
    from round9_i2_rope import SemanticEngine, PositionProbe, SYN, DENSE
    rows, meta = job
    os.environ.setdefault("PIERS_WEIGHTS_ROOT",str(ROOT.parent/"weights"))
    engine = SemanticEngine(ROOT, "i2", 0, dict(mode="class_aware"))
    torch = engine.torch

    class FixedState(PositionProbe):
        def __init__(self):
            super().__init__(engine)
            self.value = None
            attention = engine.model.memory_bank.sam_model.memory_attention
            for i, block in enumerate(attention.layers):
                m = block.cross_attn_image
                check(not m.training and m.num_heads==1,"Expected frozen R10 cross-attention")
                m.v_proj.register_forward_hook(self.capture_value(i,m))

        def capture_value(self,layer,cross):
            def hook(module,args,output):
                check(self.value is None,"Unconsumed V")
                self.value = (layer,cross._separate_heads(output,cross.num_heads))
            return hook

        def rotate(self,layer,original,xq,xk,freqs_cis,repeat_freqs_k=False):
            q,k = super().rotate(layer,original,xq,xk,freqs_cis,repeat_freqs_k)
            qo,ko = original(xq,xk,freqs_cis,repeat_freqs_k=True)
            i,values = self.value
            self.value = None
            check(i==layer and values.shape==k.shape and torch.equal(q,qo),"Q/K/V mismatch")
            self.stats.append(describe(torch,q,ko,k,values))
            return q,k

    probe = FixedState()
    output = []
    for i, row in enumerate(rows):
        k = row["key"]
        path = Path(row["path"])
        old = (SYN if row["profile"]=="syn" else DENSE)/(k+".npz")
        new = REF/(k+".npz")
        audit = new.with_suffix(".json")
        check(digest(path)==row["rgb"] and engine.checkpoint_sha256==row["checkpoint"]
              and digest(old)==row["sparse"] and digest(audit)==meta[k]
              and read(audit)["prediction"]==digest(new),"Changed input "+k)
        probe.stats = []
        probe.begin_image(i==0)
        p,_,report = engine.predict(path,project_on_device=True)
        indices, log = probe.audit(report)
        check(probe.value is None and len(probe.stats)==64,"Missing diagnostic")
        with np.load(new) as z, np.load(old) as b:
            check(np.array_equal(z["base"],p.argmax(0))
                  and np.array_equal(z["indices"],indices),"R9 path changed "+k)
            flip = (z["base"]!=b["base"]).reshape(8,50,32,64).sum((1,3))
        x = torch.stack(probe.stats).cpu().numpy().reshape(16,4,64,len(FIELDS))
        span,tv,bound,dist,rad,scaled,alt,joint,change = np.moveaxis(x,-1,0)
        excess = np.stack((tv-bound,scaled-tv,scaled-alt)).max((1,2,3))
        check(np.isfinite(x).all() and np.all(rad>0) and excess.max()<=2e-6,"Bound failed")
        output.append(dict(means=x.mean(2), maps=spatial(x), excess=excess, flips=flip,
                           dense_checks=log["dense_checks"]))
        if not i%4:
            print("paired QKV",k,i+1,len(rows),flush=True)
    return output


def infer(n, out):
    from round9_i2_rope import rows_for, save
    rows = rows_for("syn")+rows_for("dense")
    check(1<=n<=len(rows) and rows==read(REF/"protocol.json")["rows"],"R9 cohort")
    meta = {r["key"]:r["audit"] for r in read(REF/"frozen.json")["records"]}
    out.mkdir(exist_ok=False,parents=True)
    save(out/"protocol.json",dict(code=digest(Path(__file__)), reference=digest(REF/"protocol.json"),
        parent=digest(Path(__file__).with_name("round9_i2_rope.py")),
        ids=[r["key"] for r in rows], workers=n, tokens=TOKENS,
        fields=FIELDS,maps=MAPS,seed=1234,bootstrap=10000,
        sample="SynPASS 80 sites, DensePASS 100 images. Same layer, Q, pre-RoPE K, V and history "
               "on the indexed trajectory. R10 grid of 64 sites, all 16 calls and four layers.",
        primary="Within-image, within-longitude top vs bottom half by normalized value-output "
                "change: difference in raw class-change rate, separately per dataset.",
        secondary="Corrected, broken and other changed valid pixels. Compare TV, spatial "
                  "two-way demeaning and image-level heterogeneity. Historical exploratory data.",
        region="8x32 model-output tiles. Each column matches direction, layer and history length. "
               "Tie break by increasing row. Recursion differs between the two final segmenters."))
    with ProcessPoolExecutor(max_workers=n) as pool:
        parts = list(pool.map(worker, [(rows[j::n],meta) for j in range(n)]))
    records = [parts[j%n][j//n] for j in range(len(rows))]
    dest = out/"observations.npz"
    with dest.open("xb") as f:
        np.savez_compressed(f,**{k:np.stack([r[k] for r in records]) for k in records[0]})
    save(out/"frozen.json",dict(protocol=digest(out/"protocol.json"),observations=digest(dest),
                                physical_forwards=18*len(rows),query_count=4096*len(rows)))
    print("Frozen",len(records),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--out",type=Path,default=OUT)
    args=p.parse_args()
    infer(args.workers,args.out)
