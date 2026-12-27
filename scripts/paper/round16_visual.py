"""Four outdoor inference paths. Run prediction to completion before opening any labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from hashlib import sha256
from pathlib import Path
import numpy as np
from PIL import Image
from round11_active import ROOT, manifest, require, read, digest
from round11_lite import Stream, save

OUT = ROOT/"runs/round16/visual"
ARMS = ["d18", "s18", "d12", "s12"]
LAYOUT = [[512*i+d for d in (0,171,341)] for i in range(4)]
CHECKPOINT = "ec0c607a6247651cb8c5eb04e3c15a7ae4b067655c4ca6cb5b6ff9d80adaba85"


def trace(arm):
    m = 4096 if arm.startswith("d") else 128
    return ([i*m for i in range(1,9)]*2 if arm.endswith("18") else [m,2*m]*4)


def spec(rows):
    return dict(arms=ARMS,rows=[{k:r[k] for k in ("key","group","part","rgb")} for r in rows],
                checkpoint=CHECKPOINT, code=digest(Path(__file__)), layout=LAYOUT, order=[0,2,1,3],
                sources={n:digest(Path(__file__).with_name(n+".py")) for n in
                         ("round11_lite","round11_orbit","round9_i2_rope","round11_cyclic")},
                engine=digest(ROOT/"scripts/piers/full_model_semantic.py"),
                traces={a:trace(a) for a in ARMS},text=False,calibration=False,precision="fp32",
                primary="s12 minus d18, native mapped 13-class mIoU in DensePASS100 and both SynPASS strata separately.",
                scope="R11 images. Legacy 18 forward/reverse, zero extra views, direct GPU projection. "
                      "12 circular: periodic bicubic, four independent histories and tapered pair sums. "
                      "Sparse 12 restores rotary indices. Hard labels only. No training.")


class Outdoor:
    def __init__(self,arm):
        from study_inference import SemanticEngine
        import torch
        self.arm=arm
        self.t=torch
        self.index=arm=="s12"
        if self.index:
            from round9_i2_rope import rotate_selected, bind_cross_only
            from round11_cyclic import Cyclic
            self.obj=Stream()
            self.engine=self.obj.engine
            self.rotate_selected=rotate_selected
            a=self.obj.bank.sam_model.memory_attention
            self.retrieval=self.obj.bank.sparse_retriever.retrieve
            self.obj.bank.sparse_retriever.retrieve=partial(Cyclic.retrieve,self)
            a.register_forward_pre_hook(partial(Cyclic.collect,self),with_kwargs=True)
            for i,layer in enumerate(a.layers):
                bind_cross_only(layer.cross_attn_image,partial(Cyclic.rotate,self,i))
        else:
            self.engine=SemanticEngine(ROOT,"dense" if arm.startswith("d") else "i2",0,
                                       dict(mode="class_aware") if arm=="s18" else None)
        self.model=self.engine.model
        self.bank=self.model.memory_bank
        self.bank.sam_model.memory_attention.register_forward_pre_hook(self.record,with_kwargs=True)
        require(self.engine.checkpoint_sha256==CHECKPOINT and not self.model.training
                and all(not w.is_floating_point() or w.dtype==torch.float32 for w in self.model.parameters()),
                "Wrong weights or precision")
        self.col=torch.arange(1024,device="cuda")
        self.rows=torch.arange(400,device="cuda")*1024//400
        self.taper=torch.sin((self.col[:512]+.5)*(np.pi/512)).square()

    def record(self,module,args,kw):
        self.tokens.append(len(kw["memory"]))

    def circular(self,path):
        from round11_orbit import periodic
        t=self.t
        with Image.open(path) as im:
            require(im.size==(2048,400),"Input dimensions")
            rgb=periodic(np.asarray(im.convert("RGB")))
        x=t.from_numpy(rgb).permute(2,0,1).contiguous().float().div(255)
        x=((x-self.engine.mean)/self.engine.std).cuda()
        self.pending,self.indices,self.rotations=[],None,0
        if self.index:
            self.obj.vol=[]
        def group(i):
            self.bank._init_output_dict_source()
            if self.index:
                self.obj.cache={}
            buf=t.zeros((13,400,853),device="cuda",dtype=t.float32)
            for j,start in enumerate(LAYOUT[i]):
                patch=x.index_select(2,(self.col+2*start)%4096).unsqueeze(0).contiguous()
                logits=self.model(j,patch)[0]
                prob=logits[0].float().index_select(1,self.rows)[:,:,::2].softmax(0)
                offset=start-512*i
                buf[:,:,offset:offset+512]+=prob.mul_(self.taper)
                del prob,patch,logits
            self.bank._init_output_dict_source()
            if self.index:
                self.obj.cache={}
            return buf
        def pair(i):
            left,right=group(i),group(i+2)
            canvas=t.zeros((13,400,2048),device="cuda",dtype=t.float32)
            for start,part in ((512*i,left),(512*(i+2),right)):
                size=min(2048-start,853)
                canvas[:,:,start:start+size]+=part[:,:,:size]
                if size<853:
                    canvas[:,:,:853-size]+=part[:,:,size:]
            return canvas
        total=pair(0)
        total.add_(pair(1))
        norm=total.sum(0)
        require(bool((norm.min()>0)&t.isfinite(total).all()),"Coverage")
        require(not self.pending and self.rotations==(32 if self.index else 0),"Rotations")
        return total.div_(norm).argmax(0).byte().cpu().numpy()

    def predict(self,path):
        self.tokens=[]
        for k in ("calls","fallbacks","max_tokens"):
            self.engine.audit[k]=0
        with self.t.no_grad():
            if self.arm.endswith("18"):
                _,y,info=self.engine.predict(path,project_on_device=True)
                require(info["forward_calls"]==18 and info["I3_budget"]==0,"Extra views")
            else:
                y=self.circular(path)
        require(self.tokens==trace(self.arm) and not self.engine.audit["fallbacks"],
                "Memory audit "+str(self.tokens))
        require(y.shape==(400,2048) and y.dtype==np.uint8 and y.max()<13,"Mask")
        return y


def worker(job):
    arm,rows,smoke=job
    model=Outdoor(arm)
    records={}
    for j,r in enumerate(rows):
        key=r["key"]
        path=Path(r["path"])
        require(digest(path)==r["rgb"] and r["checkpoint"]==CHECKPOINT,"Wrong RGB or checkpoint")
        y=model.predict(path)
        if not smoke:
            with (OUT/arm/(key+".npy")).open("xb") as f:
                np.save(f,y,allow_pickle=False)
        records[key]=sha256(y.tobytes()).hexdigest()
        if j%16==0:
            print(arm,j+1,len(rows),key,records[key][:10],flush=True)
    return arm,records


def run(smoke):
    rows=manifest(ROOT/"runs/round10")
    p=spec(rows)
    if not smoke:
        OUT.mkdir(parents=True,exist_ok=False)
        save(OUT/"protocol.json",p)
        for arm in ARMS:
            (OUT/arm).mkdir()
    tasks=[]
    # Shard the two long schedules more heavily. Only inference runs concurrently.
    for arm,n in zip(ARMS,(4,4,3,3)):
        n=1 if smoke else n
        tasks.extend((arm,rows[:1] if smoke else rows[j::n],smoke) for j in range(n))
    by={a:{} for a in ARMS}
    with ProcessPoolExecutor(len(tasks)) as pool:
        for task in as_completed([pool.submit(worker,x) for x in tasks]):
            arm,records=task.result()
            by[arm].update(records)
    if not smoke:
        records=[dict(key=r["key"],sha=[by[a][r["key"]] for a in ARMS]) for r in rows]
        save(OUT/"frozen.json",dict(protocol=digest(OUT/"protocol.json"),records=records))
    print("PASS",len(by["d18"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    run(p.parse_args().smoke)
