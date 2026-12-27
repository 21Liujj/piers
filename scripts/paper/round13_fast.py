"""SPAN8 calibrated deployment, paired wall time and label-free decision audit."""
import argparse
from hashlib import sha256
from pathlib import Path
import time
import numpy as np
from PIL import Image

from round10_ring_score import compare
from round13_indoor import (ROOT, W, H, STAGE1, save, read, digest, require, trace, layout)
from round13_predict import Posterior, ALL, apply, design, encode
from round13_timing import compute_pids, MIB, WARM, N

OUT=ROOT/"runs/round13/fast"
ARM="c4_index"
METHODS=("macro","balanced")
PATHS=["legacy18_macro","cpu_macro","gpu_macro","gpu_balanced"]
GAP=1e-4


class Head:
    """Fold centering and slope into 8x8 weights. Resolve close calls in reference FP32."""
    def __init__(self,t,p,method):
        self.p,self.method=p,method
        w=np.asarray(p["affine" if method=="macro" else method],np.float64)
        self.bias=w[0]+(np.asarray(p["macro"],np.float64) if method=="macro" else 0)
        matrix=(np.eye(8)*p["beta"]+(w[1:]-w[1:].mean(0))/4)
        self.mat=t.tensor(matrix.T.copy(),device="cuda",dtype=t.float32)
        self.offset=t.tensor(self.bias[:,None],device="cuda",dtype=t.float32)
        self.w=w.astype(np.float32)

    def __call__(self,prob):
        p=prob.view(8,-1)
        scores=self.mat@p.clamp(1e-7,1).log()+self.offset
        require(bool(scores.isfinite().all()),"Nonfinite score")
        top,ids=scores.topk(2,dim=0)
        out=ids[0].byte()
        close=(top[0]-top[1]<=GAP).nonzero().flatten()
        self.resolved=len(close)
        if self.resolved:
            # Preserve the CPU evaluation's order of operations for borderline pixels.
            x=encode(p[:,close].T.contiguous().cpu().numpy())
            z=x*np.float32(self.p["beta"])+design(x)@self.w
            if self.method=="macro":
                z+=np.asarray(self.p["macro"],np.float32)
            pred=out.cpu().numpy()
            pred[close.cpu().numpy()]=z.argmax(1)
        else:
            pred=out.cpu().numpy()
        return pred.reshape(H,W)


class Fast(Posterior):
    def setup(self,params):
        self.t.backends.cuda.matmul.allow_tf32=False
        self.heads={k:Head(self.t,params[ARM],k) for k in METHODS}
        self.params=params

    def circular(self,rgb,arm):
        if self.head is None:
            return super().circular(rgb,arm)
        t=self.t
        s=self.engine
        x=t.from_numpy(rgb.copy()).permute(2,0,1).float()/255
        x=((x-s.mean)/s.std).cuda()
        maps=[]
        for history in layout(arm):
            self.bank._init_output_dict_source()
            labels={}
            total=t.zeros((8,H,W),device="cuda",dtype=t.float32)
            for f,start in enumerate(history):
                patch=x.index_select(2,(self.col+start)%W).unsqueeze(0).contiguous()
                out=s.model(f,patch,historical_pseudo_labels=labels or None)
                pred=out[0] if isinstance(out,(list,tuple)) else out
                require(pred.shape==(1,8,H,H),"Unexpected semantic output")
                labels[f]=pred.argmax(1).detach()
                prob=pred[0].float().softmax(0)*self.taper
                size=min(H,W-start)
                total[:,:,start:start+size]+=prob[:,:,:size]
                if size<H:
                    total[:,:,:H-size]+=prob[:,:,size:]
                del pred,out,prob
            maps.append(total)
        self.bank._init_output_dict_source()
        merged=(maps[0]+maps[2])+(maps[1]+maps[3])
        del maps,total
        merged.div_(merged.sum(0))
        return self.head(merged)

    def segment(self,rgb,path):
        method=path.split("_")[-1]
        self.head=None
        if path.startswith("gpu_"):
            self.head=self.heads[method]
            return self.predict(rgb,ARM)
        arm="legacy18" if path.startswith("legacy18_") else ARM
        prob,raw,_=self.export(rgb,arm)
        return apply(prob,raw,self.params[arm],method)


def spec(root):
    p=root/"round13"
    d=p/"transfer"
    decisions=read(d/"decisions.json")
    require(decisions["model"]==digest(d/"model.json") and decisions["arms"]==ALL,
            "Frozen predictions do not match the calibrator")
    return dict(code=digest(Path(__file__)),predict=digest(Path(__file__).with_name("round13_predict.py")),
                model=decisions["model"],decisions=digest(d/"decisions.json"),
                posterior=digest(d/"frozen.json"),timing=digest(p/"timing/protocol.json"),
                order=PATHS+PATHS[::-1],gap=GAP,seed=1234,draws=10000,
                scope="FP32 warm PNG through CPU class IDs, calibrated. Two reversed passes, "
                      "12 paired images, batch one. Excludes labels, text, model load and PNG write. "
                      "CPU export includes hard-map and posterior diagnostics. No other GPU workers "
                      "observed at per-image boundaries. Frozen posterior replay is not timed.")


def run(a):
    require(not compute_pids(),"GPU busy")
    root=ROOT/"runs/round13"
    d=root/"transfer"
    protocol=spec(ROOT/"runs")
    locked=read(d/"decisions.json")["records"]
    warmtest=read(root/"timing/protocol.json")["rows"]
    rec={r["key"]:r["sha"] for r in locked}
    m=Fast(a.weights)
    m.setup(read(d/"model.json")["params"])
    cuda=m.t.cuda
    mine=compute_pids()
    require(len(mine)==1,"Need a dedicated GPU")
    OUT.mkdir(exist_ok=False,parents=True)
    save(OUT/"protocol.json",protocol)
    blocks=[]
    for path in protocol["order"]:
        arm="legacy18" if path.startswith("legacy18_") else ARM
        name=arm+"_"+path.split("_")[-1]
        rows=[]
        cuda.empty_cache()
        for r in warmtest:
            k=r["key"]
            f=a.images/(k+".png")
            ref=d/"decisions"/(k+".npz")
            require(digest(f)==r["rgb"] and digest(ref)==rec[k],"Changed input")
            require(mine==compute_pids(),"Other GPU work")
            cuda.synchronize()
            cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            with Image.open(f) as img:
                x=np.asarray(img.convert("RGB"))
            pred=m.segment(x,path)
            cuda.synchronize()
            ms=1000*(time.perf_counter()-start)
            mem=cuda.max_memory_allocated()/MIB
            require(mine==compute_pids(),"Other GPU work")
            with np.load(ref,allow_pickle=False) as z:
                delta=int((pred!=z["pred"][ALL.index(name)]).sum())
            rows.append(dict(key=k,ms=ms,peak_mib=mem,changed=delta,
                             sha=sha256(pred.tobytes()).hexdigest(),tokens=list(m.engine.trace)))
        blocks.append(dict(path=path,rows=rows))
        print(path,np.mean([r["ms"] for r in rows[WARM:]]),sum(r["changed"] for r in rows),flush=True)
    save(OUT/"blocks.json",dict(protocol=digest(OUT/"protocol.json"),gpu=cuda.get_device_name(),
         torch=str(m.t.__version__),cuda=m.t.version.cuda,blocks=blocks))
    frozen={r["key"]:r["sha"] for r in read(d/"frozen.json")["records"]}
    audit=[]
    for i,r in enumerate(locked):
        k=r["key"]
        ref=d/"decisions"/(k+".npz")
        f=d/(k+".npz")
        require(digest(f)==frozen[k] and digest(ref)==r["sha"],"Changed reference")
        with np.load(f,allow_pickle=False) as z:
            p=m.t.from_numpy(z[ARM]).cuda()
        with np.load(ref,allow_pickle=False) as z:
            original=z["pred"]
        item=dict(key=k)
        for name,head in m.heads.items():
            y=head(p)
            diff=int(np.count_nonzero(y!=original[ALL.index(ARM+"_"+name)]))
            item[name]=dict(resolved=head.resolved,changed=diff,sha=sha256(y.tobytes()).hexdigest())
        audit.append(item)
        if i%60==0:
            print("replay",i+1,flush=True)
    save(OUT/"audit.json",audit)
    stats=summarize(ROOT/"runs")
    save(OUT/"metrics.json",stats)
    print(stats,flush=True)


def summarize(root):
    d=root/"round13/fast"
    specfile=d/"protocol.json"
    p=read(specfile)
    require(p==spec(root),"Unexpected protocol")
    b=read(d/"blocks.json")
    rows=read(d.parent/"timing/protocol.json")["rows"]
    order=[r["key"] for r in rows]
    require(b["protocol"]==digest(specfile) and len(order)==WARM+N and
            [v["path"] for v in b["blocks"]]==p["order"],"Order or cohort")
    audit=read(d/"audit.json")
    keys=[r["key"] for r in read(d.parent/"transfer/decisions.json")["records"]]
    require(len(set(keys))==len(keys)==373 and [r["key"] for r in audit]==keys,"Replay cohort")
    lookup={r["key"]:r for r in audit}
    out=dict(protocol=digest(specfile),audit=digest(d/"audit.json"),blocks=digest(d/"blocks.json"),
             gpu=b["gpu"],pixels=len(audit)*H*W,methods={},timings={},speedup={})
    for method in METHODS:
        stats=[r[method] for r in audit]
        require(all(0<=s["changed"]<=W*H and 0<=s["resolved"]<=W*H for s in stats),"Count range")
        out["methods"][method]=dict(changed=sum(s["changed"] for s in stats),
                                    resolved=sum(s["resolved"] for s in stats))
    rng=np.random.default_rng(p["seed"])
    idx=rng.integers(0,N,(p["draws"],N))
    paired={}
    for path in PATHS:
        arm="legacy18" if path.startswith("legacy18_") else ARM
        blocks=[r["rows"] for r in b["blocks"] if r["path"]==path]
        require(all([r["key"] for r in block]==order for block in blocks),"Sequence")
        for u,v in zip(*blocks):
            for rec in (u,v):
                require(rec["ms"]>0 and rec["peak_mib"]>0 and rec["tokens"]==list(trace(arm)),
                        "Timing record")
                if path.startswith("gpu"):
                    ref=lookup[rec["key"]][path.split("_")[-1]]
                    require(rec["sha"]==ref["sha"] and rec["changed"]==ref["changed"],"Replay drift")
                else:
                    require(rec["changed"]==0,"Reference drift")
            require(u["sha"]==v["sha"],"Nondeterministic class maps")
        ms=np.array([[r["ms"] for r in block[WARM:]] for block in blocks])
        peak=max(r["peak_mib"] for block in blocks for r in block[WARM:])
        avg=ms.mean(0)
        paired[path]=np.r_[avg.mean(),avg[idx].mean(1)]
        out["timings"][path]=dict(mean=float(ms.mean()),p50=float(np.median(ms)),
           p95=float(np.percentile(ms,95)),peak_mib=peak,blocks=ms.mean(1).tolist())
    for base in PATHS[:2]:
        ratio=paired[base]/paired["gpu_macro"]
        out["speedup"]["gpu_macro_vs_"+base]=[float(ratio[0]),*np.quantile(ratio[1:],[.025,.975]).tolist()]
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["run","verify","predict"])
    parser.add_argument("--weights",type=Path)
    parser.add_argument("--images",type=Path)
    parser.add_argument("--image",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--method",choices=METHODS,default="macro")
    parser.add_argument("--model",type=Path,default=ROOT/"results/round13/transfer/model.json")
    args=parser.parse_args()
    if args.stage=="verify":
        stats=summarize(ROOT/"results")
        receipt=read(ROOT/"results/round13/transfer/deployment.json")
        require(receipt["checkpoint"]==STAGE1 and receipt["verified"] and
                receipt["adapter"]==digest(args.model) and sum(receipt["counts"].values())==H*W,
                "Deployment receipt")
        require(compare(stats,read(ROOT/"results/round13/fast/metrics.json")),"Statistics changed")
        print("PASS paired calibrated timings and 373 posterior replay records",stats["methods"])
    elif args.stage=="predict":
        require(args.output.suffix.lower()==".png" and not args.output.exists(),"Choose new PNG output")
        with Image.open(args.image) as f:
            require(f.size==(W,H),"Expected 1024 x 512 panorama")
            x=np.asarray(f.convert("RGB"))
        model=Fast(args.weights)
        model.setup(read(args.model)["params"])
        y=model.segment(x,"gpu_"+args.method)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open("xb") as f:
            Image.fromarray(y).save(f,format="PNG")
        print("PNG SHA256",digest(args.output))
    else:
        run(args)
