"""Image-only SPAN8 posteriors from the frozen historical and four-history paths."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import numpy as np
from PIL import Image

from round13_indoor import (ROOT, STAGE1, LORA, CLASSES, Indoor, W, H, cost, layout,
                            digest, read, save, require, sources as indoor_sources)

ARMS=["legacy18","c4_index"]
OUT=ROOT/"runs/round13/transfer"
RELEASE=ROOT/"results/indoor_matched20261112"
PARTS={"calib":104,"heldout":373}


def sources():
    files=[Path(__file__),RELEASE/"inference_calib.json"]
    files.extend(RELEASE/"training"/("split_"+k+".jsonl") for k in PARTS)
    return {**indoor_sources(),**{p.name:digest(p) for p in files}}


def manifest():
    rows=[]
    for part,n in PARTS.items():
        # Only split membership and area identifiers are used. No masks are opened.
        split=RELEASE/"training"/("split_"+part+".jsonl")
        records=[json.loads(s) for s in split.read_text(encoding="utf8").splitlines() if s.strip()]
        area={r["id"]:r["area"] for r in records}
        inputs=read(RELEASE/("inference_"+part+".json"))
        require(len(area)==len(records)==len(inputs)==n,"Cohort size")
        for r in inputs:
            k=r["image_id"]
            m=re.fullmatch(r"camera_[0-9a-f]+_([A-Za-z0-9_]+)_frame_equirectangular_domain_rgb",k)
            require(m and k in area and (area[k]=="area5")== (part=="heldout")
                    and Path(r["path"]).name==k+".png","Invalid ID "+k)
            rows.append(dict(key=k,part=part,group=area[k]+"_"+m[1],rgb=r["input_sha256"]))
    require(len({r["key"] for r in rows})==len(rows)==477,"Repeated image")
    return rows


class Posterior(Indoor):
    def circular(self,rgb,arm):
        # Same stream, memory hooks and arithmetic as Indoor.circular. Keep the
        # normalized FP32 tensor alive across the final category decision.
        require(arm=="c4_index","Expected C4 with true memory indices")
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
        merged=(maps[0]+maps[2])+(maps[1]+maps[3])
        merged.div_(merged.sum(0))
        decision=merged.argmax(0).byte().cpu().numpy()
        self.prob=merged.cpu().numpy()
        return decision

    def export(self,rgb,arm):
        self.prob=None
        if arm=="legacy18":
            # Capture the original per-window softmax and two-direction merge
            # before its optional half-precision path. This worker is single-threaded.
            from utils import tools
            original=tools.merge_width_scatter_np
            def record(*args,**kw):
                result=original(*args,**kw)
                raw=result[0]
                require(raw.dtype==np.float32,"Expected full precision legacy merge")
                self.prob=raw/np.maximum(raw.sum(0,keepdims=True),1e-8)
                self.unscaled=raw.argmax(0).astype(np.uint8)
                return result
            tools.merge_width_scatter_np=record
            try:
                pred=self.predict(rgb,arm)
            finally:
                tools.merge_width_scatter_np=original
            require(np.array_equal(pred,self.unscaled),"Legacy argmax changed")
        else:
            pred=self.predict(rgb,arm)
        v=self.prob
        require(v.shape==(8,H,W) and v.dtype==np.float32 and np.isfinite(v).all()
                and v.min()>=0 and v.max()<=1 and np.abs(v.sum(0)-1).max()<1e-5,
                "Invalid posterior")
        diff=int(np.count_nonzero(v.argmax(0)!=pred))
        if self.indexed:
            require(diff==0,"Indexed decision mismatch")
        return v,pred,diff


def references(folder):
    if folder is None:
        return {},None
    p=read(folder/"protocol.json")
    f=read(folder/"frozen.json")
    rec={r["key"]:r for r in f["records"]}
    require(f["protocol"]==digest(folder/"protocol.json") and p["checkpoint"]==STAGE1
            and p["lora"]==LORA and p["sources"]==indoor_sources()
            and set(rec)=={r["key"] for r in p["rows"]} and set(ARMS)<=set(p["arms"]),
            "Wrong indoor source")
    return rec,digest(folder/"frozen.json")


def worker(args):
    rows,images,weights,ref,smoke=args
    model=Posterior(weights)
    prior,_=references(ref)
    records=[]
    for i,r in enumerate(rows):
        key=r["key"]
        path=images/(key+".png")
        require(digest(path)==r["rgb"],key)
        with Image.open(path) as image:
            require(image.size==(W,H),"Native image expected")
            rgb=np.asarray(image.convert("RGB"))
        data,changes={},{}
        for a in ARMS:
            data[a],data[a+"_hard"],changes[a]=model.export(rgb,a)
        if key in prior:
            path=ref/(key+".npz")
            require(digest(path)==prior[key]["sha"],"Reference corruption "+key)
            with np.load(path,allow_pickle=False) as z:
                for a in ARMS:
                    require(np.array_equal(z[a],data[a+"_hard"]),"Changed hard output "+key+" "+a)
        if smoke:
            print(key,"argmax after normalization",changes,"prior",key in prior,flush=True)
            continue
        file=OUT/(key+".npz")
        with file.open("xb") as out:
            np.savez(out,**data)
        calls,tokens=map(sum,zip(*(cost(a) for a in ARMS)))
        records.append(dict(key=key,sha=digest(file),calls=calls,tokens=tokens,
                            normalized_argmax_changes=changes,matched_prior=key in prior))
        if i%5==0:
            print("transfer",key,i+1,len(rows),changes,flush=True)
    return records


def run(a):
    rows=manifest()
    if a.stage=="list":
        for r in rows:
            if a.part=="all" or a.part==r["part"]:
                print(r["key"]+".png")
        return
    require(a.part=="all","Part filter is only for list")
    ref=a.reference
    prior,fingerprint=references(ref)
    if a.stage=="smoke":
        one=next((r for r in rows if r["key"] in prior),rows[0])
        worker(([one],a.images,a.weights,ref,True))
        print("PASS full precision posteriors")
        return
    n=a.workers
    require(1<=n<=len(rows) and digest(a.weights)==STAGE1,"Weights or worker count")
    require(all((a.images/(r["key"]+".png")).is_file() for r in rows),"Missing RGB")
    OUT.mkdir(exist_ok=False,parents=True)
    save(OUT/"protocol.json",dict(rows=rows,arms=ARMS,workers=n,seed=1234,bootstrap=10000,
         sources=sources(),classes=CLASSES,checkpoint=STAGE1,lora=LORA,
         layouts={a:layout(a) for a in ARMS},prior=fingerprint,
         primary="Frozen SPAN8 inference on 104 calibration and 373 Area5 images. "
                 "Legacy sparse 18 windows vs four histories with indexed rotation. "
                 "No label image access or weight updates in this stage.",
         outputs="FP32 [8,512,1024] probabilities and separate uint8 *_hard maps. "
                 "Legacy hard decisions use the actual unnormalized FP32 sums."))
    tasks=[(rows[i::n],a.images,a.weights,ref,False) for i in range(n)]
    with ProcessPoolExecutor(max_workers=n) as pool:
        records=sum(pool.map(worker,tasks),[])
    require(len(records)==len(rows) and {r["key"] for r in records if r["matched_prior"]}==set(prior),
            "Missing images or historical matches")
    save(OUT/"frozen.json",dict(protocol=digest(OUT/"protocol.json"),records=records))
    print("Frozen",len(records),"prior hard checks",len(prior),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["list","smoke","infer"])
    parser.add_argument("--part",choices=["all","calib","heldout"],default="all")
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--reference",type=Path,help="Prior runs/round13/indoor directory for exact checks")
    parser.add_argument("--weights",type=Path,default=ROOT/"runs/INDOOR-FOLD1-20261109/train/indoor_lora_last.pth")
    parser.add_argument("--images",type=Path,default=Path("/root/autodl-tmp/data_extra/Stanford2d3d_Seg/images"))
    run(parser.parse_args())
