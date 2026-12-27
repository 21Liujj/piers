"""Streaming circular semantic inference. No text branch, GT, or training."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
import re
import json
import time
import numpy as np
from PIL import Image
from round11_active import ROOT, manifest, require, digest, read

OUT=ROOT/"runs/round11/lite"
DEFAULT_ARMS=["fp18","fp10","bf18","bf12","bf10","bf8"]


def save(file,obj):
    with file.open("x") as f:
        json.dump(obj,f,allow_nan=False,indent=2)


def plan(n):
    require(n in (8,10,12,18),"Unknown window count")
    m=n//2
    grid=[(i*2048+n//2)//n for i in range(n)]
    starts=grid[::2]+[grid[((m|1)-2*i)%n] for i in range(m)]
    require(sorted(starts)==grid,"Circular sampling failed")
    return starts


def count(n):
    m=n//2
    return 128*m*(m-1)


def architecture(model):
    param=list(model.parameters())
    buf=list(model.buffers())
    def volume(items):
        return sum(p.numel()*p.element_size() for p in items)
    return dict(parameters=sum(x.numel() for x in param),parameter_bytes=volume(param),
                buffer_bytes=volume(buf),dtypes={str(t):sum(x.numel() for x in param if x.dtype==t)
                for t in sorted({x.dtype for x in param},key=str)})


class Stream:
    def __init__(self):
        from study_inference import SemanticEngine
        self.engine=SemanticEngine(ROOT,"i2",0,dict(mode="class_aware"))
        self.t=self.engine.torch
        self.model=self.engine.model
        self.bank=self.model.memory_bank
        r=self.bank.sparse_retriever
        self.original=r.retrieve
        r.retrieve=self.retrieve
        self.bank.sam_model.memory_attention.register_forward_pre_hook(self.observe,with_kwargs=True)
        self.rows=self.t.arange(400,device="cuda")*1024//400
        self.columns=self.t.arange(1024,device="cuda")
        self.weights=self.t.sin((self.t.arange(512,device="cuda")+.5)*(np.pi/512)).square()
        self.precision="fp"

    def set_precision(self,mode):
        require(mode in ("fp","bf","amp") and self.precision=="fp","Invalid mode transition")
        if mode=="bf":
            # Keep floating buffers such as positional tables at their native precision.
            for p in self.model.parameters():
                if p.is_floating_point():
                    p.data=p.data.bfloat16()
        self.precision=mode

    def retrieve(self,**kw):
        f,t=map(int,re.search(r"_f(\d+)_p(\d+)_",kw["memory_id"]).groups())
        prev=f-(self.bank.num_maskmem-t)
        require(0<=prev<f,"History order")
        if prev not in self.cache:
            a,b,idx,stats=self.original(**kw)
            require(len(idx)==128 and not stats.fallback_used,"Retrieval budget")
            self.cache[prev]=idx,stats
            return a,b,idx,stats
        idx,stats=self.cache[prev]
        return (kw["memory_tokens"].index_select(0,idx),kw["pos_tokens"].index_select(0,idx),
                idx,replace(stats,cache_hit=True,memory_id=kw["memory_id"]))

    def observe(self,module,args,kw):
        m=kw["memory"]
        self.vol.append((len(m),m.numel()*m.element_size()))

    def run(self,path,n):
        torch=self.t
        with Image.open(path) as im:
            require(im.size==(2048,400),"Expected canonical ERP")
            rgb=np.array(im.convert("RGB").resize((4096,1024),Image.Resampling.BICUBIC))
        x=torch.from_numpy(rgb).permute(2,0,1).contiguous().float().div(255)
        tensor=((x-self.engine.mean)/self.engine.std).cuda()
        self.vol=[]
        for k in ("calls","fallbacks","max_tokens"):
            self.engine.audit[k]=0
        m=n//2
        merged=torch.zeros((13,400,2048),device="cuda",dtype=torch.float32)
        ctx=nullcontext() if self.precision=="fp" else torch.autocast(
            device_type="cuda",dtype=torch.bfloat16,cache_enabled=True)
        with torch.no_grad(),ctx:
            for i,start in enumerate(plan(n)):
                f=i%m
                if f==0:
                    self.bank._init_output_dict_source()
                    self.cache={}
                patch=tensor.index_select(2,(start*2+self.columns)%4096)
                # install_fixed_memory already records each frame's pseudo-label.
                logits=self.model(f,patch.unsqueeze(0).contiguous())[0]
                prob=logits[0].float().index_select(1,self.rows)[:,:,::2].softmax(0)
                del logits
                prob.mul_(self.weights)
                length=min(512,2048-start)
                merged[:,:,start:start+length]+=prob[:,:,:length]
                if length<512:
                    merged[:,:,:512-length]+=prob[:,:,length:]
                del prob
        self.bank._init_output_dict_source()
        self.cache={}
        require([v[0] for v in self.vol]==[128*f for f in range(1,m)]*2
                and self.engine.audit["calls"]==2*(m-1) and not self.engine.audit["fallbacks"],
                "Invalid memory path")
        norm=merged.sum(0)
        merged.div_(norm)
        ok=torch.isfinite(merged).all() & (norm.min()>0)
        pred=merged.half().argmax(0).byte().cpu().numpy()
        require(bool(ok),"Nonfinite or uncovered prediction")
        return pred


def model_bytes(engine,out,mode):
    state=engine.model.state_dict()
    file=out/("semantic_"+mode+".pt")
    engine.t.save(state,file)
    return dict(**architecture(engine.model),file_bytes=file.stat().st_size,sha=digest(file))


def smoke(mode):
    out=ROOT/"runs/round11"/("lite_probe_"+mode)
    out.mkdir(exist_ok=False,parents=True)
    rows=manifest(ROOT/"runs/round10")
    row=rows[0]
    obj=Stream()
    fp=model_bytes(obj,out,"fp")
    p=obj.run(row["path"],18)
    with np.load(ROOT/"runs/round10/ring"/(row["key"]+".npz")) as z:
        print("FP map differences",np.count_nonzero(p!=z["ring_taper"]),flush=True)
    obj.set_precision(mode)
    half=model_bytes(obj,out,mode)
    for n in (8,10,12,18):
        pred=obj.run(row["path"],n)
        print(mode,n,obj.vol,np.mean(pred!=p),flush=True)
    save(out/"probe.json",dict(fp=fp,reduced=half))
    print("PASS",fp,half,flush=True)


def worker(job):
    rows,out,arms=job
    obj=Stream()
    rec=[]
    for precision in dict.fromkeys(re.sub("[0-9]","",a) for a in arms):
        if precision!="fp":
            obj.set_precision(precision)
        for j,r in enumerate(rows):
            k=r["key"]
            file=Path(r["path"])
            require(digest(file)==r["rgb"] and obj.engine.checkpoint_sha256==r["checkpoint"],k)
            tmp=out/"tmp"/(k+".npz")
            pred={}
            if precision!="fp":
                with np.load(tmp) as old:
                    pred.update(dict(old))
            for a in arms:
                if a.startswith(precision):
                    pred[a]=obj.run(file,int(a[len(precision):]))
            final=set(pred)==set(arms)
            dest=out/(k+".npz") if final else tmp
            with dest.open("xb") as f:
                np.savez_compressed(f,**pred)
            if final:
                n=[int(re.search(r"\d+",a)[0]) for a in arms]
                rec.append(dict(key=k,sha=digest(dest),calls=sum(n),tokens=sum(map(count,n))))
            if not j%5:
                print(precision,k,j+1,len(rows),flush=True)
    return rec


def infer(n,mode):
    out=OUT
    arms=[k.replace("bf",mode) for k in DEFAULT_ARMS]
    rows=manifest(ROOT/"runs/round10")
    out.mkdir(exist_ok=False,parents=True)
    (out/"tmp").mkdir()
    save(out/"protocol.json",dict(code=digest(Path(__file__)),rows=rows,arms=arms,
         workers=n,seed=1234,bootstrap=10000,
         config=dict(precision=mode,windows={str(k):plan(k) for k in (8,10,12,18)},
                     tokens={str(k):count(k) for k in (8,10,12,18)}),
         primary=mode+"10 vs R10 ring_taper full and seam128. Report cohorts separately. "
                 "Exploratory reference margin of minus 1 mIoU point; no universal threshold.",
         scope="Image-only semantic head. No training or target labels. Same R10 ring taper. "
               "Repeated FP and BF views are study arms, never charged as one deployment."))
    with ProcessPoolExecutor(max_workers=n) as pool:
        rec=sum(pool.map(worker,[(rows[j::n],out,arms) for j in range(n)]),[])
    require(len(rec)==len(rows),"Incomplete lite inference")
    save(out/"frozen.json",dict(protocol=digest(out/"protocol.json"),records=rec))
    print("Frozen",len(rec),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["smoke","infer"])
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--mode",choices=["bf","amp"],default="bf")
    opt=p.parse_args()
    smoke(opt.mode) if opt.stage=="smoke" else infer(opt.workers,opt.mode)
