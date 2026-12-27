"""Frozen SPAN8 transfer. Image-only inference, no training or label access."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"runs/round13/indoor"
MANIFEST=ROOT/"results/indoor_matched20261112/inference_heldout.json"
ARMS=["legacy18","c2","c4","c4_index","c2_index10"]
SHIFTS=[256,512]
CLASSES=["ceiling","chair","door","floor","sofa","table","wall","window"]
STAGE1="b3bfc7f54181e62dcababce9cc47709adbc655d9ae423b85e3d37e717749ac02"
LORA="7635c438e5d2d0136b0502c35605f1ba45112eaf611a4611cc102bb9669802be"
W,H=1024,512


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    path=Path(path)
    data=path.read_bytes()
    if path.suffix in (".py",".json"):
        data=data.replace(b"\r\n",b"\n")
    return sha256(data).hexdigest()


def require(ok,where):
    if not ok:
        raise ValueError(where)


def save(path,obj):
    with path.open("x") as f:
        json.dump(obj,f,indent=2,allow_nan=False)


def sources():
    paths=[Path(__file__),MANIFEST,Path(__file__).with_name("round9_i2_rope.py")]
    paths.extend(ROOT/"scripts/piers"/("indoor_"+k+".py") for k in
                 ("matched_semantic","eval_runner","ckpt","geometry","memory_i2"))
    return {p.name:digest(p) for p in paths}


def rank(prefix,key):
    return sha256(("PIERS/R13/"+prefix+"/"+key).encode()).hexdigest()


def cohort(limit=2):
    """Sample within room-name groups from Area5, keeping the original hashes."""
    require(limit>=0,"A limit of zero uses all 373 images")
    groups={}
    for row in read(MANIFEST):
        k=row["image_id"]
        m=re.fullmatch(r"camera_[0-9a-f]+_([A-Za-z0-9_]+)_frame_equirectangular_domain_rgb",k)
        require(m and Path(row["path"]).name==k+".png","Unexpected image ID "+k)
        name=m[1]
        groups.setdefault(name,[]).append(dict(key=k,group=name,rgb=row["input_sha256"]))
    require(len(groups)==68 and sum(map(len,groups.values()))==373,"Historical rooms changed")
    rows=[]
    for name in sorted(groups):
        items=sorted(groups[name],key=lambda r:rank("view",r["key"]))
        rows.extend(items[:limit or None])
    require(len({r["key"] for r in rows})==len(rows),"Duplicate view")
    return rows


def subset(rows):
    """Exactly one image per sampled room, independent of predictions."""
    groups=sorted({r["group"] for r in rows},key=lambda g:rank("yaw_room",g))[:12]
    return [min((r["key"] for r in rows if r["group"]==g),
                key=lambda k:rank("yaw_image",k)) for g in groups]


def layout(arm):
    require(arm in ARMS,"Unknown strategy")
    if arm=="legacy18":
        x=list(range(0,513,64))
        return [x,x[::-1]]
    if arm=="c2_index10":
        x=[(i*W+5)//10 for i in range(0,10,2)]
        groups=[x,[(a+512)%W for a in x]]
    else:
        groups=[[256*g+a for a in (0,85,171)] for g in range(4)]
        if arm=="c2":
            groups[1].reverse()
            groups[3].reverse()
    n=sum(map(len,groups))
    require(sorted(sum(groups,[]))==[(i*W+n//2)//n for i in range(n)],"Unmatched grid")
    return groups


def trace(arm):
    return [64*i for g in layout(arm) for i in range(1,len(g))]


def cost(arm):
    return sum(map(len,layout(arm))),sum(trace(arm))


class Indoor:
    def __init__(self,weights):
        require(digest(weights)==STAGE1,"Expected shared SPAN8 stage 1")
        sys.path.insert(0,str(ROOT/"scripts/piers"))
        import torch
        from indoor_matched_semantic import IndoorSemanticEngine
        from round9_i2_rope import bind_cross_only,rotate_selected
        # The released indoor model and its historical legacy18 path are retained.
        self.t=torch
        self.engine=IndoorSemanticEngine(weights,"i2",0,rare_ids=(4,7))
        require(self.engine.checkpoint_sha256==STAGE1 and self.engine.lora_sha256==LORA
                and not self.engine.model.training and
                all(not p.requires_grad and (not p.is_floating_point() or p.dtype==torch.float32)
                    for p in self.engine.model.parameters()),"Frozen FP32 state required")
        self.bank=self.engine.model.memory_bank
        self.original=self.bank.sparse_retriever.retrieve
        self.bank.sparse_retriever.retrieve=self.retrieve
        self.rotate_selected=rotate_selected
        a=self.bank.sam_model.memory_attention
        a.register_forward_pre_hook(self.collect,with_kwargs=True)
        require(len(a.layers)==4,"Attention depth")
        for i,layer in enumerate(a.layers):
            bind_cross_only(layer.cross_attn_image,partial(self.rotate,i))
        self.col=torch.arange(H,device="cuda")
        self.taper=torch.sin((self.col+.5)*(np.pi/H)).square()

    def retrieve(self,*args,**kw):
        result=self.original(*args,**kw)
        if self.indexed:
            require(len(result[2])==64,"Wrong indoor token budget")
            self.pending.append(result[2])
        return result

    def collect(self,module,args,kw):
        if self.indexed:
            self.indices=self.t.cat(self.pending)
            require(len(self.indices)==len(kw["memory"]),"Index order mismatch")
            self.pending=[]

    def rotate(self,i,original,xq,xk,freqs_cis,repeat_freqs_k=False):
        require(repeat_freqs_k and i==self.rotations%4 and xq.shape[-2]==1024
                and len(freqs_cis)==1024,"Expected local 32x32 features")
        self.rotations+=1
        if self.indexed:
            require(len(self.indices)==xk.shape[-2],"Missing original positions")
            return self.rotate_selected(self.t,original,xq,xk,freqs_cis,self.indices)
        return original(xq,xk,freqs_cis,repeat_freqs_k=True)

    def circular(self,rgb,arm):
        torch=self.t
        s=self.engine
        x=torch.from_numpy(rgb.copy()).permute(2,0,1).float()/255
        x=((x-s.mean)/s.std).cuda()
        maps=[]
        for history in layout(arm):
            self.bank._init_output_dict_source()
            labels={}
            total=torch.zeros((8,H,W),device="cuda",dtype=torch.float32)
            for f,start in enumerate(history):
                patch=x.index_select(2,(self.col+start)%W).unsqueeze(0).contiguous()
                out=s.model(f,patch,historical_pseudo_labels=labels or None)
                pred=out[0] if isinstance(out,(list,tuple)) else out
                require(pred.shape==(1,8,H,H),"SPAN8 output dimensions")
                labels[f]=pred.argmax(1).detach()
                prob=pred[0].float().softmax(0)*self.taper
                size=min(H,W-start)
                total[:,:,start:start+size]+=prob[:,:,:size]
                if size<H:
                    total[:,:,:H-size]+=prob[:,:,size:]
                del pred,out,prob
            maps.append(total)
        self.bank._init_output_dict_source()
        # Opposite pairs commute bitwise under cyclic order changes.
        if len(maps)==4:
            merged=(maps[0]+maps[2])+(maps[1]+maps[3])
        else:
            merged=maps[0]+maps[1]
        norm=merged.sum(0)
        merged.div_(norm)
        ok=self.t.isfinite(merged).all() & (norm.min()>0)
        pred=merged.argmax(0).byte().cpu().numpy()
        require(bool(ok),"Coverage or numerical error")
        return pred

    def predict(self,rgb,arm):
        self.indexed=arm in ("c4_index","c2_index10")
        self.rotations=0
        self.pending=[]
        self.indices=None
        s=self.engine
        s.trace.clear()
        for k in s.audit:
            s.audit[k]=0
        with self.t.no_grad():
            if arm=="legacy18":
                # Lossless in-memory container allows the original PIL-based entry point.
                buf=BytesIO()
                Image.fromarray(rgb).save(buf,format="BMP")
                buf.seek(0)
                _,pred,_=s.predict(buf)
            else:
                pred=self.circular(rgb,arm)
        require(s.trace==trace(arm) and self.rotations==4*len(s.trace)
                and not self.pending and s.audit["fallbacks"]==0
                and s.audit["calls"]*64==sum(s.trace),"Memory audit "+arm+" "+str((s.trace,s.audit)))
        require(pred.shape==(H,W) and pred.dtype==np.uint8 and pred.max()<8,"Output range")
        return pred


def worker(job):
    rows,images,weights,selected,smoke=job
    obj=Indoor(weights)
    records=[]
    for j,r in enumerate(rows):
        k=r["key"]
        file=images/(k+".png")
        require(digest(file)==r["rgb"],"Wrong RGB "+k)
        with Image.open(file) as im:
            require(im.size==(W,H),"Wrong dimensions "+k)
            rgb=np.asarray(im.convert("RGB"))
        data={}
        calls=tokens=0
        for shift in ([0,*SHIFTS] if k in selected else [0]):
            rolled=np.roll(rgb,shift,axis=1)
            for a in ARMS:
                pred=np.roll(obj.predict(rolled,a),-shift,axis=1)
                data[a if not shift else a+"_"+str(shift)]=pred
                c,t=cost(a)
                calls+=c
                tokens+=t
                if smoke:
                    print("smoke",k,a,shift,"changed",int(np.count_nonzero(data[a]!=pred)),
                          "classes",np.unique(pred),"tokens",t,flush=True)
        if smoke:
            continue
        dest=OUT/(k+".npz")
        with dest.open("xb") as f:
            np.savez_compressed(f,**data)
        records.append(dict(key=k,sha=digest(dest),calls=calls,tokens=tokens))
        print("indoor",k,j+1,len(rows),calls,tokens,flush=True)
    return records


def run(a):
    rows=cohort(a.limit)
    selected=subset(rows)
    if a.stage=="list":
        for r in rows:
            print(r["key"]+".png")
        return
    if a.stage=="smoke":
        one=rows[0]
        worker(([one],a.images,a.weights,[one["key"]],True))
        print("PASS shared checkpoint, indoor token and rotation audit")
        return
    n=a.workers
    require(1<=n<=len(rows) and digest(a.weights)==STAGE1,"Weights or workers")
    require(all((a.images/(r["key"]+".png")).is_file() for r in rows),"Missing RGB")
    OUT.mkdir(exist_ok=False,parents=True)
    save(OUT/"protocol.json",dict(rows=rows,limit=a.limit,arms=ARMS,subset=selected,
         shifts=SHIFTS,sources=sources(),workers=n,seed=1234,bootstrap=10000,classes=CLASSES,
         checkpoint=STAGE1,lora=LORA,layouts={k:layout(k) for k in ARMS},
         primary="C4 minus C2, 90-degree raw changed pixel rate and full SPAN8 mIoU. "
                 "Same four three-view histories except two orientations. Room-name bootstrap.",
         scope="Area5 historical evaluation images. Released supervised LoRA and decoder, "
               "no additional training or label access. FP32 semantic branch alone. "
               "Rotations on 12 deterministic room names. No calibration or text branch."))
    with ProcessPoolExecutor(max_workers=n) as pool:
        tasks=[(rows[i::n],a.images,a.weights,selected,False) for i in range(n)]
        rec=sum(pool.map(worker,tasks),[])
    require(len(rec)==len(rows),"Incomplete")
    save(OUT/"frozen.json",dict(protocol=digest(OUT/"protocol.json"),records=rec))
    print("Frozen",len(rec),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["list","smoke","infer"])
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--limit",type=int,default=2,help="Maximum views per room, zero for all")
    parser.add_argument("--weights",type=Path,default=ROOT/"runs/INDOOR-FOLD1-20261109/train/indoor_lora_last.pth")
    parser.add_argument("--images",type=Path,default=Path("/root/autodl-tmp/data_extra/Stanford2d3d_Seg/images"))
    run(parser.parse_args())
