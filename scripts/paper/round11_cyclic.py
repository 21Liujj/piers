"""Combined low-budget model with a half-turn group action on two memory histories."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import numpy as np
from PIL import Image
from round11_active import ROOT, manifest, require, digest, read
from round11_canon import cohort, sample
from round11_lite import count, plan, save

OUT=ROOT/"runs/round11/cyclic"
ARMS=["ring10","orbit10","index10","index14"]
SHIFT=["ring10","index10","index14"]


def sources():
    return {k:digest(Path(__file__).with_name("round11_"+k+".py"))
            for k in ("cyclic","q8","deploy","lite","orbit")}


def layout(arm):
    require(arm in ARMS,"Unknown schedule")
    n=int(arm[-2:])
    starts=[(2048*i+n//2)//n for i in range(n)]
    first=starts[::2]
    second=[(x+1024)%2048 for x in first]
    require(sorted(first+second)==starts,"Half-turn does not exchange the two sweeps")
    return plan(n) if arm=="ring10" else first+second


class Cyclic:
    def __init__(self,weights,sha):
        from round11_q8 import load
        from round9_i2_rope import bind_cross_only,rotate_selected
        self.obj,_=load(weights,sha)
        self.rotate_selected=rotate_selected
        a=self.obj.bank.sam_model.memory_attention
        self.retrieval=self.obj.bank.sparse_retriever.retrieve
        self.obj.bank.sparse_retriever.retrieve=self.retrieve
        a.register_forward_pre_hook(self.collect,with_kwargs=True)
        for i,layer in enumerate(a.layers):
            bind_cross_only(layer.cross_attn_image,partial(self.rotate,i))

    def retrieve(self,**kw):
        result=self.retrieval(**kw)
        if self.index:
            self.pending.append(result[2])
        return result

    def collect(self,module,args,kw):
        if self.index:
            self.indices=self.obj.t.cat(self.pending)
            require(len(self.indices)==len(kw["memory"]),"Lost positional alignment")
            self.pending=[]

    def rotate(self,i,original,xq,xk,freqs_cis,repeat_freqs_k=False):
        require(repeat_freqs_k and i==self.rotations%4,"Unexpected rotary call")
        self.rotations+=1
        if self.index:
            return self.rotate_selected(self.obj.t,original,xq,xk,freqs_cis,self.indices)
        return original(xq,xk,freqs_cis,repeat_freqs_k=True)

    def run(self,path,arm,shift=0):
        from round11_orbit import periodic
        s=self.obj
        torch=s.t
        starts=layout(arm)
        m=len(starts)//2
        self.index=arm.startswith("index")
        self.pending=[]
        self.indices=None
        self.rotations=0
        with Image.open(path) as im:
            require(im.size==(2048,400),"Expected a 2048x400 panorama")
            rgb=np.asarray(im.convert("RGB"))
        if shift:
            rgb=np.roll(rgb,shift,axis=1)
        x=torch.from_numpy(periodic(rgb)).permute(2,0,1).contiguous().float().div(255)
        x=((x-s.engine.mean)/s.engine.std).cuda()
        s.vol=[]
        for k in ("calls","fallbacks","max_tokens"):
            s.engine.audit[k]=0
        total=torch.zeros((13,400,2048),device="cuda",dtype=torch.float32)
        with torch.no_grad(),torch.autocast(device_type="cuda",dtype=torch.bfloat16,cache_enabled=True):
            for j,start in enumerate(starts):
                f=j%m
                if not f:
                    s.bank._init_output_dict_source()
                    s.cache={}
                patch=x.index_select(2,(start*2+s.columns)%4096)
                logits=s.model(f,patch.unsqueeze(0).contiguous())[0]
                prob=logits[0].float().index_select(1,s.rows)[:,:,::2].softmax(0)
                del logits
                prob.mul_(s.weights)
                length=min(512,2048-start)
                total[:,:,start:start+length]+=prob[:,:,:length]
                if length<512:
                    total[:,:,:512-length]+=prob[:,:,length:]
                del prob
        s.bank._init_output_dict_source()
        s.cache={}
        require(not self.pending and self.rotations==8*(m-1) and
                [v[0] for v in s.vol]==[128*f for f in range(1,m)]*2 and
                s.engine.audit["calls"]==2*(m-1) and not s.engine.audit["fallbacks"],"Invalid memory")
        norm=total.sum(0)
        total.div_(norm)
        ok=torch.isfinite(total).all() & (norm.min()>0)
        pred=total.half().argmax(0).byte().cpu().numpy()
        require(bool(ok),"Invalid coverage")
        return np.roll(pred,-shift,axis=1) if shift else pred


def worker(job):
    rows,subset,weights,sha=job
    stream=Cyclic(weights,sha)
    rec=[]
    for i,r in enumerate(rows):
        file=Path(r["path"])
        k=r["key"]
        require(digest(file)==r["rgb"],k)
        data={a:stream.run(file,a) for a in ARMS}
        if k in subset:
            data.update({a+"_180":stream.run(file,a,1024) for a in SHIFT})
        dest=OUT/(k+".npz")
        with dest.open("xb") as f:
            np.savez_compressed(f,**data)
        n=[int(a.split("_")[0][-2:]) for a in data]
        rec.append(dict(key=k,sha=digest(dest),calls=sum(n),tokens=sum(map(count,n))))
        if not i%5:
            print("Cyclic",k,i+1,len(rows),flush=True)
    return rec


def infer(n,weights,sha):
    rows=manifest(ROOT/"runs/round10")
    subset=sample(cohort(ROOT/"runs"))
    require(1<=n<=len(rows) and sha==read(OUT.parent/"q8/protocol.json")["sha256"],"Q8 mismatch")
    OUT.mkdir(exist_ok=False,parents=True)
    save(OUT/"protocol.json",dict(rows=rows,subset=subset,sources=sources(),workers=n,
         seed=1234,bootstrap=10000,arms=ARMS,layouts={k:layout(k) for k in ARMS},shift=SHIFT,
         sha256=sha,primary="Exploratory follow-up. Q8, periodic bicubic. index10 vs ring10 "
         "full mIoU and changes under 180 degree roll at matched cost. No label access. "
         "orbit10 isolates history direction. index14 tests additional coverage."))
    with ProcessPoolExecutor(max_workers=n) as pool:
        records=sum(pool.map(worker,[(rows[j::n],subset,weights,sha) for j in range(n)]),[])
    require(len(records)==len(rows),"Incomplete")
    save(OUT/"frozen.json",dict(records=records,protocol=digest(OUT/"protocol.json")))
    print("Frozen",len(records),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["predict","infer"])
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--arm",choices=ARMS,default="index10")
    parser.add_argument("--image",type=Path)
    parser.add_argument("--output",type=Path)
    opt=parser.parse_args()
    if opt.stage=="predict":
        require(opt.image and opt.output,"Image and destination required")
        pred=Cyclic(opt.weights,opt.sha256).run(opt.image,opt.arm)
        with opt.output.open("xb") as f:
            Image.fromarray(pred).save(f,format="PNG")
        print(digest(opt.output))
    else:
        infer(opt.workers,opt.weights,opt.sha256)
