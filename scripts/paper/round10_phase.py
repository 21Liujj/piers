"""Match Q and pre-rotation K exactly. Check the total variation bound per query."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def subset(ref):
    def rank(r):
        return sha256(("phase10/"+r["key"]).encode()).hexdigest()
    rows=read(ref/"protocol.json")["rows"]
    return sum([sorted([r for r in rows if r["profile"]==s],key=rank)[:12]
                for s in ("syn","dense")],[])


def worker(rows):
    from round9_i2_rope import SemanticEngine, PositionProbe, OUT
    engine=SemanticEngine(ROOT,"i2",0,dict(mode="class_aware"))
    torch=engine.torch

    class Perturbation(PositionProbe):
        def rotate(self,layer,original,xq,xk,freqs_cis,repeat_freqs_k=False):
            q,k=super().rotate(layer,original,xq,xk,freqs_cis,repeat_freqs_k)
            qo,ko=original(xq,xk,freqs_cis,repeat_freqs_k=True)
            if not torch.equal(q,qo):
                raise ValueError("Queries changed")
            # Sixty-four fixed sites, one per 8x8 cell. All keys, no subsampling.
            ix=torch.arange(4,64,8,device=q.device)
            idx=(64*ix[:,None]+ix[None]).flatten()
            sub=q.index_select(-2,idx).float()/q.shape[-1]**.5
            a,b=(sub@v.float().transpose(-1,-2) for v in (ko,k))
            delta=b-a
            span=delta.amax(-1)-delta.amin(-1)
            tv=.5*(a.softmax(-1)-b.softmax(-1)).abs().sum(-1)
            change=(a.argmax(-1)!=b.argmax(-1)).float()
            self.stats.append(torch.stack([span,tv,change],-1))
            return q,k

    probe=Perturbation(engine)
    out=[]
    for j,r in enumerate(rows):
        path=Path(r["path"])
        if digest(path)!=r["rgb"] or engine.checkpoint_sha256!=r["checkpoint"]:
            raise ValueError("Source changed")
        probe.stats=[]
        probe.begin_image(j==0)
        p,_,audit=engine.predict(path,project_on_device=True)
        probe.audit(audit)
        with np.load(OUT/(r["key"]+".npz")) as z:
            if not np.array_equal(p.argmax(0),z["base"]):
                raise ValueError("Instrumentation changed the R9 map")
        out.append(torch.stack(probe.stats).cpu().numpy().reshape(16,4,-1,64,3))
    return np.stack(out)


def run(out,ref,n):
    from concurrent.futures import ProcessPoolExecutor
    from round6_vision import save
    out.mkdir(exist_ok=False,parents=True)
    rows=subset(ref)
    save(out/"protocol.json",dict(code=digest(Path(__file__)),ids=[r["key"] for r in rows],
        reference=digest(ref/"protocol.json"),workers=n,
        model="Counterfactual at fixed indexed-path state. Same Q, K and selected indices.",
        sample="12 per cohort by SHA rank, every layer, 64 fixed query sites, every selected key.",
        columns=["logit_span","attention_tv","argmax_changed"]))
    with ProcessPoolExecutor(max_workers=n) as pool:
        result=list(pool.map(worker,[rows[j::n] for j in range(n)]))
    x=np.empty((24,*result[0].shape[1:]),np.float32)
    for j,a in enumerate(result):
        x[j::n]=a
    np.savez_compressed(out/"attention.npz",x=x)


def summarize(out,ref):
    proto=read(out/"protocol.json")
    if (proto["ids"]!=[r["key"] for r in subset(ref)] or proto["code"]!=digest(Path(__file__))
            or proto["reference"]!=digest(ref/"protocol.json")):
        raise ValueError("Changed protocol")
    with np.load(out/"attention.npz") as z:
        x=z["x"].astype(float)
    if x.shape[:3]!=(24,16,4) or x.shape[-2:]!=(64,3) or not np.isfinite(x).all():
        raise ValueError("Invalid samples")
    span,tv,change=x.transpose(5,0,1,2,3,4)
    bound=np.tanh(span/4)
    if (tv.min()<0 or (tv-bound).max()>2e-6 or not np.isin(change,[0,1]).all()):
        raise ValueError("Invalid attention bound")
    result={"sha":digest(out/"attention.npz")}
    for part,s in [("syn",slice(12)),("dense",slice(12,24))]:
        result[part]=dict(n=int(tv[s].size),mean_tv=float(tv[s].mean()),
            mean_bound=float(bound[s].mean()),max_excess=float((tv[s]-bound[s]).max()),
            argmax_change_pct=float(100*change[s].mean()),
            layer_mean_tv=tv[s].mean((0,1,3,4)).tolist())
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["run","verify"])
    p.add_argument("--workers",type=int,default=4)
    opt=p.parse_args()
    root=ROOT/("runs" if opt.mode=="run" else "results")
    out,ref=root/"round10/phase",root/"round9/i2_rope"
    if opt.mode=="run":
        run(out,ref,opt.workers)
    report=summarize(out,ref)
    if opt.mode=="run":
        with (out/"metrics.json").open("x") as dest:
            json.dump(report,dest,indent=2)
    else:
        saved=read(out/"metrics.json")
        if saved["sha"]!=report["sha"]:
            raise ValueError("Counts changed")
        for part in ("syn","dense"):
            for k in report[part]:
                np.testing.assert_allclose(report[part][k],saved[part][k],atol=1e-10,rtol=0)
    print(report)
