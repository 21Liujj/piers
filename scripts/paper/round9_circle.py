"""R9 follow-up. Control local vs global vs periodic phase with matched retrieval."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import math
import os

from round9_i2_rope import (PositionProbe, SemanticEngine, TOKENS, OUT as LOCAL,
                           rows_for, sha, save, read, np, validate_indices)

OUT = LOCAL.parent / "circle"
ARMS = ("linear", "periodic")


class PanoramaProbe(PositionProbe):
    def table(self, freqs, layer):
        torch = self.engine.torch
        # 4096-wide model input. Origins of consecutive crops are 384 px apart.
        # x is measured in 16-px cells. Vertical phases remain exactly as trained.
        key = (self.arm, layer)
        if key not in self.tables:
            d = freqs.shape[1] // 2
            if freqs.shape[0] != 4096 or freqs.shape[1] != 2*d:
                raise ValueError("Unexpected axial basis")
            wx = torch.angle(freqs[1, :d]).double()
            x = torch.arange(257, device=freqs.device, dtype=torch.float64)
            if self.arm == "periodic":
                wx = (wx * (256 / math.tau)).round() * (math.tau / 256)
            phase = x[:, None] * wx
            horizontal = torch.polar(torch.ones_like(phase), phase).to(freqs.dtype)
            if self.arm == "periodic" and not torch.allclose(horizontal[0], horizontal[-1], atol=1e-6):
                raise ValueError("Nonperiodic phase")
            grid = torch.cat((horizontal[:256].expand(64, -1, -1),
                              freqs[::64, None, d:].expand(-1, 256, -1)), -1)
            if self.arm == "linear" and not torch.allclose(grid[:, :64].reshape_as(freqs), freqs, atol=1e-5):
                raise ValueError("Global origin differs from pretrained phase")
            # View i starts at 24*i in ERP coordinates, including reversed passes.
            self.tables[key] = torch.stack([grid[:, t*24:t*24+64].reshape_as(freqs) for t in range(9)])
        return self.tables[key]

    def rotate(self, layer, original, xq, xk, freqs_cis, repeat_freqs_k=False):
        torch, idx = self.engine.torch, self.active
        slot = len(self.reads) - 1
        f = 1 + slot % 8
        if (idx is None or not repeat_freqs_k or layer != len(self.layers[-1])
                or xq.shape[-2] != 4096 or xk.shape[-2] != len(idx) or len(idx) != 128*f):
            raise ValueError("Lost memory alignment")
        table = self.table(freqs_cis, layer)
        order = list(range(9)) if slot < 8 else list(range(8, -1, -1))
        q, _ = original(xq, xk[..., :0, :], table[order[f]])
        b = torch.arange(f, device=idx.device).repeat_interleave(128)
        if slot >= 8:
            b = 8 - b
        pairs = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
        k = torch.view_as_real(pairs * table[b, idx]).flatten(3).type_as(xk)
        if self.check_reference and layer == 0:
            # Independent dense pre-rotation then gather for each source window.
            for j in range(f):
                loc = idx[j*128:(j+1)*128]
                part = xk[..., j*128:(j+1)*128, :]
                scratch = torch.zeros_like(xq).index_copy_(-2, loc, part)
                expected, _ = original(scratch, part[..., :0, :], table[order[j]])
                if not torch.equal(expected.index_select(-2, loc), k[..., j*128:(j+1)*128, :]):
                    raise ValueError("Selected keys fail dense comparison")
            self.dense_checks += 1
        self.layers[-1].append(layer)
        return q, k


def worker(job):
    rows, out = job
    os.environ.setdefault("PIERS_WEIGHTS_ROOT", str(LOCAL.parents[2].parent / "weights"))
    engine = SemanticEngine(LOCAL.parents[2], "i2", 0, dict(mode="class_aware"))
    probe = PanoramaProbe(engine)
    probe.tables = {}
    records = []
    for i, row in enumerate(rows):
        key, source = row["key"], Path(row["path"])
        if sha(source) != row["rgb"] or engine.checkpoint_sha256 != row["checkpoint"]:
            raise ValueError("Unpaired data")
        for arm in ARMS:
            probe.arm = arm
            probe.begin_image(i == 0)
            p, _, report = engine.predict(source, project_on_device=True)
            indices, trace = probe.audit(report)
            if p.shape != (13,400,2048) or not np.isfinite(p).all():
                raise ValueError("Bad scores")
            dest = out / arm / (key + ".npz")
            with dest.open("xb") as fp:
                np.savez_compressed(fp, base=p.argmax(0).astype(np.uint8), indices=indices)
            records.append(dict(key=key, arm=arm, sha=sha(dest), checks=trace["dense_checks"]))
        if not i % 5:
            print("both", key, i+1, "/", len(rows), flush=True)
    return records


def infer(args):
    rows = rows_for("syn") + rows_for("dense")
    if read(LOCAL / "protocol.json")["rows"] != rows:
        raise ValueError("Cohort mismatch")
    if args.limit:
        rows = rows[:args.limit]
    out = args.out
    n = min(len(rows), args.workers)
    out.mkdir(exist_ok=False)
    for arm in ARMS:
        (out / arm).mkdir()
    save(out / "protocol.json", dict(rows=rows, arms=ARMS, workers=n, pilot=bool(args.limit),
        code=sha(Path(__file__)), parent=sha(Path(__file__).with_name("round9_i2_rope.py")),
        controls=sha(LOCAL/"metrics.json"), tokens=TOKENS, seed=1234, bootstrap=10000,
        primary="periodic minus linear, whole image, each historical dataset. Exploratory.",
        secondary="linear vs indexed, periodic vs indexed and original sparse",
        method="Whole panorama x=24*window+xlocal. Linear retains angular frequencies. "
               "Periodic uses nearest integer harmonics on Z/256. Both rotate memory cross Q and K."))
    with ProcessPoolExecutor(max_workers=n) as pool:
        records = sum(pool.map(worker, [(rows[j::n], out) for j in range(n)]), [])
    save(out/"frozen.json", dict(protocol=sha(out/"protocol.json"), records=records))
    print("Frozen", len(records), flush=True)


def score(out):
    from round9_i2_rope_score import collect
    from round7_allocation import iou
    proto, lock = read(out/"protocol.json"), read(out/"frozen.json")
    if (proto["pilot"] or proto["rows"] != rows_for("syn")+rows_for("dense")
            or sha(Path(__file__)) != proto["code"] or lock["protocol"] != sha(out/"protocol.json")
            or proto["parent"] != sha(Path(__file__).with_name("round9_i2_rope.py"))
            or proto["controls"] != sha(LOCAL/"metrics.json")):
        raise ValueError("Protocol changed")
    found = set()
    for r in lock["records"]:
        file = out/r["arm"]/(r["key"]+".npz")
        if sha(file) != r["sha"]:
            raise ValueError("Changed prediction")
        with np.load(file) as z:
            validate_indices(z["indices"])
        found.add((r["arm"],r["key"]))
    if (found != {(a,r["key"]) for a in ARMS for r in proto["rows"]} or len(found)!=360 or
            len(lock["records"])!=360 or sum(r["checks"] for r in lock["records"])!=32*proto["workers"]):
        raise ValueError("Missing records")
    result = {}
    for part in ("syn","dense"):
        rows = [r for r in proto["rows"] if r["profile"]==part]
        ref = LOCAL/(part+"_paired.npz")
        if sha(ref) != read(LOCAL/"metrics.json")[part]["paired"]:
            raise ValueError("Changed controls")
        with np.load(ref) as z:
            ids, groups, hist = z["ids"], z["groups"], z["hist"]
        for arm in ARMS:
            keys, grp, h, _ = collect(out/arm, part, rows)
            if (keys != ids.tolist() or grp != groups.tolist() or not np.array_equal(h[:,:2],hist[:,:2])):
                raise ValueError("Baseline mismatch")
            hist = np.concatenate([hist,h[:,2:]],axis=1)
        n = len(ids)
        w = np.vstack([np.ones(n),np.random.default_rng(1234).multinomial(n,np.full(n,1/n),10000)])
        names = ["dense","1024","indexed",*ARMS]
        s = {a:iou(w@hist[:,i]) for i,a in enumerate(names)}
        d = {}
        for a,b in (("periodic","linear"),("linear","indexed"),("periodic","indexed"),("periodic","1024")):
            v = s[a]-s[b]
            d[a+"-"+b] = [float(v[0]),*np.quantile(v[1:],[.025,.975]).tolist()]
        dest = out/(part+"_paired.npz")
        with dest.open("xb") as stream:
            np.savez_compressed(stream,ids=ids,groups=groups,hist=hist,arms=names)
        result[part] = dict(n=n,mIoU={a:float(v[0]) for a,v in s.items()},delta_pp=d,paired=sha(dest))
        print(part,result[part],flush=True)
    save(out/"metrics.json",result)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=["infer","score"])
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--limit",type=int,default=0)
    opts = p.parse_args()
    infer(opts) if opts.stage=="infer" else score(opts.out)
