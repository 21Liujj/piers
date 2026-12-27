"""A800 single-process, batch-one measurements. No DRAM counters inferred."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from hashlib import sha256
from dataclasses import replace
from functools import partial
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"runs/round11/cost"
ARMS=["dense","reuse","indexed","flat","fresh"]
ORDER=ARMS+ARMS[::-1]
LENGTHS=list(range(128,1025,128))*2
MIB=2**20
WARM=2
N=12
MEASURES=["wall_ms","attention_ms","peak_alloc_mib","memory_mib","peak_memory_mib",
          "position_mib","tokens","peak_tokens","selection_ms"]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path,obj):
    with path.open("x") as f:
        json.dump(obj,f,allow_nan=False,indent=2)


def idle():
    return not subprocess.check_output(["nvidia-smi","--query-compute-apps=pid",
                                        "--format=csv,noheader"],text=True).strip()


def summary_rows():
    prior=read(ROOT/"runs/round9/i2_rope/protocol.json")
    return sorted([r for r in prior["rows"] if r["profile"]=="syn"],
                  key=lambda r:sha256(("R11/runtime/"+r["key"]).encode()).hexdigest())[:N+WARM]


class Sampler:
    """Same choices as R9/R10 without diagnostic tensors or synchronous equality probes."""
    def __init__(self,engine,arm):
        from round9_i2_rope import bind_cross_only,rotate_selected
        from round9_i2 import quotas,erp_cells
        self.rotate_key=rotate_selected
        self.quotas=quotas
        self.cells=erp_cells
        self.engine=engine
        self.t=engine.torch
        self.bank=engine.model.memory_bank
        self.arm=arm
        self.variable=arm in ("flat","fresh")
        self.indexed=arm in ("indexed","flat","fresh")
        attn=self.bank.sam_model.memory_attention
        attn.register_forward_pre_hook(self.enter,with_kwargs=True)
        attn.register_forward_hook(self.leave)
        if arm!="dense":
            r=self.bank.sparse_retriever
            self.source=r.retrieve
            r.retrieve=self.retrieve
        if self.indexed:
            for i,layer in enumerate(attn.layers):
                bind_cross_only(layer.cross_attn_image,partial(self.rotate,i))

    def reset(self):
        self.times,self.selector,self.vol,self.pending=[],[],[],[]
        self.cache,self.history={},{}
        self.n_rot=0
        self.idx=None

    def event(self):
        event=self.t.cuda.Event(enable_timing=True)
        event.record()
        return event

    def retrieve(self,**kw):
        begin=self.event()
        f,t=map(int,re.search(r"_f(\d+)_p(\d+)_",kw["memory_id"]).groups())
        prev=f-(self.bank.num_maskmem-t)
        slot=len(self.vol)
        key=(slot//8,prev)
        if f!=slot%8+1 or not 0<=prev<f:
            raise ValueError("History mismatch")
        if not self.variable and key in self.cache:
            idx,stats=self.cache[key]
            out=(kw["memory_tokens"].index_select(0,idx),kw["pos_tokens"].index_select(0,idx),
                 idx,replace(stats,cache_hit=True,memory_id=kw["memory_id"]))
        else:
            if self.variable:
                kw["target_tokens"]=self.quotas(self.arm,f)[prev]
            if self.arm=="fresh":
                torch=self.t
                u=kw["uncertainty_map"].float()
                if prev==0:
                    self.covered=torch.zeros(64*256,device=u.device,dtype=torch.bool)
                if key not in self.history:
                    self.history[key]=torch.zeros(4096,device=u.device,dtype=torch.bool)
                cells=self.cells(torch.arange(4096,device=u.device),prev,slot>=8)
                penalty=2*self.covered[cells].float()+self.history[key].float()
                kw["uncertainty_map"]=u-penalty*(u.max()-u.min()+1)
            out=self.source(**kw)
            idx,stats=out[2:]
            if not self.variable:
                self.cache[key]=idx,stats
            if self.arm=="fresh":
                self.covered[cells[idx]]=True
                self.history[key][idx]=True
        if self.indexed:
            self.pending.append(idx)
        self.selector.append((begin,self.event()))
        return out

    def enter(self,module,args,kw):
        self.start=self.event()
        m,p=kw["memory"],kw["memory_pos"]
        self.vol.append((len(m),m.numel()*m.element_size(),p.numel()*p.element_size()))
        if self.indexed:
            self.idx=self.t.cat(self.pending)
            if len(self.idx)!=len(m):
                raise ValueError("Key positions missing")
            self.pending.clear()

    def rotate(self,layer,original,xq,xk,freqs_cis,repeat_freqs_k=False):
        if not repeat_freqs_k or self.idx is None or layer!=self.n_rot%4:
            raise ValueError("Rotary path changed")
        self.n_rot+=1
        return self.rotate_key(self.t,original,xq,xk,freqs_cis,self.idx)

    def leave(self,module,args,out):
        self.times.append((self.start,self.event()))
        self.idx=None

    def measure(self,audit):
        tokens,m,p=map(list,zip(*self.vol))
        expected=[576]*16 if self.variable else [n*(32 if self.arm=="dense" else 1) for n in LENGTHS]
        if (audit["forward_calls"]!=18 or audit["weights_updated"] or audit["ground_truth_reads"]
                or audit["memory_audit"]["fallbacks"] or tokens!=expected or len(self.times)!=16
                or len(self.selector)!=(0 if self.arm=="dense" else 72)
                or self.n_rot!=64*int(self.indexed)):
            raise ValueError("Budget check failed")
        return dict(attention_ms=sum(a.elapsed_time(b) for a,b in self.times),
                    selection_ms=sum(a.elapsed_time(b) for a,b in self.selector),
                    tokens=sum(tokens),peak_tokens=max(tokens),memory_mib=sum(m)/MIB,
                    position_mib=sum(p)/MIB,peak_memory_mib=max(m)/MIB)


def reference(k,arm):
    from PIL import Image
    paths={"dense":"round8/matched","reuse":"round8/seam","indexed":"round9/i2_rope",
           "flat":"round10/memory/idx_flat","fresh":"round10/memory/idx_fresh"}
    folder=ROOT/"runs"/paths[arm]
    if arm=="dense":
        with Image.open(folder/(k+".png")) as im:
            return np.array(im)
    with np.load(folder/(k+".npz")) as z:
        return z["base"]


def benchmark(i,out):
    from study_inference import SemanticEngine
    p=read(out/"protocol.json")
    arm=ORDER[i]
    cfg=dict(mode="class_aware")
    if arm in ("flat","fresh"):
        cfg.update(budget=576,keep_ratio=576/32768)
    if not idle():
        raise RuntimeError("GPU no longer exclusive")
    engine=SemanticEngine(ROOT,"dense" if arm=="dense" else "i2",0,cfg)
    sampler=Sampler(engine,arm)
    cuda=engine.torch.cuda
    data=[]
    for j,r in enumerate(p["rows"]):
        file=Path(r["path"])
        if digest(file)!=r["rgb"] or r["checkpoint"]!=engine.checkpoint_sha256:
            raise ValueError("Input changed")
        sampler.reset()
        cuda.synchronize()
        cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        prob,_,audit=engine.predict(file,project_on_device=True)
        cuda.synchronize()
        ms=(time.perf_counter()-start)*1000
        record=dict(image=r["key"],arm=arm,wall_ms=ms,peak_alloc_mib=cuda.max_memory_allocated()/MIB,
                    **sampler.measure(audit))
        pred=prob.argmax(0).astype(np.uint8)
        ref=reference(r["key"],arm)
        record.update(changed_pixels=int(np.count_nonzero(pred!=ref)),
                      prediction=sha256(pred.tobytes()).hexdigest(),reference=sha256(ref.tobytes()).hexdigest())
        if j>=WARM:
            data.append(record)
    save(out/f"block{i}.json",dict(arm=arm,records=data,gpu=cuda.get_device_name(),
         torch=str(engine.torch.__version__),cuda=str(engine.torch.version.cuda)))
    print(i,arm,float(np.mean([r["wall_ms"] for r in data])),
          "different pixels",sum(r["changed_pixels"] for r in data),flush=True)


def summarize(out):
    p=read(out/"protocol.json")
    if p["code"]!=digest(Path(__file__)) or p["order"]!=ORDER:
        raise ValueError("Protocol mismatch")
    rows=p["rows"][WARM:]
    ids=[r["key"] for r in rows]
    blocks=[read(out/f"block{i}.json") for i in range(len(ORDER))]
    if (len(set(ids))!=N or [b["arm"] for b in blocks]!=ORDER
            or any([r["image"] for r in b["records"]]!=ids for b in blocks)
            or len({b["gpu"] for b in blocks})!=1):
        raise ValueError("Unpaired timing samples")
    result=dict(gpu=blocks[0]["gpu"],torch=blocks[0]["torch"],cuda=blocks[0]["cuda"],
                n=N,order=ORDER,arms={},delta={},protocol=digest(out/"protocol.json"))
    means={}
    for arm in ARMS:
        a,b=[v["records"] for v in blocks if v["arm"]==arm]
        if any(i["prediction"]!=j["prediction"] for i,j in zip(a,b)):
            raise ValueError("Nondeterministic map across repeated blocks")
        stats={"different_pixels":sum(r["changed_pixels"] for r in a)}
        for k in MEASURES:
            x=np.array([[r[k] for r in block] for block in (a,b)])
            means[arm,k]=x.mean(0)
            stats[k]=dict(mean=float(x.mean()),p50=float(np.median(x)),p95=float(np.percentile(x,95)))
        result["arms"][arm]=stats
    take=np.random.default_rng(1234).integers(N,size=(10000,N))
    for a,b in (("indexed","reuse"),("flat","indexed"),("fresh","flat"),("fresh","indexed"),
                ("reuse","dense"),("indexed","dense"),("flat","dense"),("fresh","dense")):
        diff={}
        for k in MEASURES:
            d=means[a,k]-means[b,k]
            diff[k]=[float(d.mean()),*np.quantile(d[take].mean(1),[.025,.975]).tolist()]
        result["delta"][a+"-"+b]=diff
    return result


def verify(x,y):
    if isinstance(x,dict):
        if x.keys()!=y.keys():
            raise ValueError("Fields differ")
        for k in x:
            verify(x[k],y[k])
    elif isinstance(x,(str,list)):
        if x!=y:
            raise ValueError("Digest, block order or contrast mismatch")
    else:
        np.testing.assert_allclose(x,y,rtol=1e-9,atol=1e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["run","block","verify"])
    parser.add_argument("--block",type=int)
    args=parser.parse_args()
    if args.stage=="run":
        if not idle():
            raise RuntimeError("Wait until accuracy workers have stopped")
        OUT.mkdir(exist_ok=False,parents=True)
        save(OUT/"protocol.json",dict(rows=summary_rows(),order=ORDER,warm=WARM,images=N,
             code=digest(Path(__file__)),seed=1234,bootstrap=10000,
             primary="Indexed vs reuse, paired file-to-output batch-one time. Other contrasts secondary.",
             detail="Two reversed runs. Same memory hooks. No concurrent inference. "
                    "Bytes count only memory and position tensors entering attention. Not HBM traffic.",
             counters="A800 Nsight Compute probe returned ERR_NVGPUCTRPERM. No DRAM counter estimates."))
        for i in range(len(ORDER)):
            subprocess.run([sys.executable,"-u",__file__,"block","--block",str(i)],check=True)
        save(OUT/"metrics.json",summarize(OUT))
    elif args.stage=="block":
        benchmark(args.block,OUT)
    else:
        root=ROOT/"results/round11/cost"
        verify(summarize(root),read(root/"metrics.json"))
        print("PASS timing, input lengths, repeated predictions and paired contrasts.")
