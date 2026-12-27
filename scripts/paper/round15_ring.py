"""Order opposite histories in pairs and keep each subtotal on its 683-column support."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from round13_indoor import Indoor,ROOT,H,W,STAGE1,LORA,require,read,digest,save,layout,trace
from round13_transfer import manifest
from round13_transfer_score import label,split
from round14_predict import dense_c4,raw_ids

OUT=ROOT/"runs/round15/ring"
ARMS=["dense12","paired12"]


class Paired(Indoor):
    def circular(self,rgb,arm):
        require(arm=="c4_index","Only the 12-view indexed path is supported")
        t=self.t
        s=self.engine
        x=t.from_numpy(rgb.copy()).permute(2,0,1).float()/255
        x=((x-s.mean)/s.std).cuda()
        groups=layout(arm)

        def local(h):
            self.bank._init_output_dict_source()
            labels={}
            size=h[-1]-h[0]+H
            require(size==683,"Unexpected support")
            partial=t.zeros((8,H,size),device="cuda",dtype=t.float32)
            for f,start in enumerate(h):
                patch=x.index_select(2,(self.col+start)%W).unsqueeze(0).contiguous()
                out=s.model(f,patch,historical_pseudo_labels=labels or None)
                pred=out[0] if isinstance(out,(list,tuple)) else out
                labels[f]=pred.argmax(1).detach()
                offset=start-h[0]
                partial[:,:,offset:offset+H]+=pred[0].float().softmax(0)*self.taper
                del pred,out,patch
            self.bank._init_output_dict_source()
            return partial

        def pair(i):
            left=local(groups[i])
            right=local(groups[i+2])
            canvas=t.zeros((8,H,W),device="cuda",dtype=t.float32)
            for j,part in [(i,left),(i+2,right)]:
                offset=groups[j][0]
                first=min(part.shape[2],W-offset)
                canvas[:,:,offset:offset+first]+=part[:,:,:first]
                if first<part.shape[2]:
                    canvas[:,:,:part.shape[2]-first]+=part[:,:,first:]
            return canvas

        merged=pair(0)
        merged.add_(pair(1))
        norm=merged.sum(0)
        merged.div_(norm)
        ok=t.isfinite(merged).all() & (norm.min()>0)
        pred=merged.argmax(0).byte().cpu().numpy()
        require(bool(ok),"Invalid coverage")
        return pred


def create(name,weights):
    import torch
    from indoor_matched_semantic import IndoorSemanticEngine
    from round13_fast import Fast
    if name=="paired12":
        return Paired(weights)
    if name=="o12":
        return Indoor(weights)
    require(name=="dense12","Unknown path")
    e=IndoorSemanticEngine(weights,"dense",0)
    require(e.lora_sha256==LORA and e.checkpoint_sha256==STAGE1,"Wrong weights")
    model=dense_c4(e,torch,Fast)
    model.head=raw_ids
    return model


def segment(model,name,rgb):
    if name!="dense12":
        return model.predict(rgb,"c4_index")
    model.engine.trace.clear()
    with model.t.no_grad():
        pred=model.circular(rgb,"c4")
    require(model.engine.trace==[16*i for i in trace("c4")],"Dense attention trace")
    return pred


def worker(job):
    name,weights,images,rows=job
    model=create(name,weights)
    prior=OUT.parents[1]/"round13/factor"
    frozen={r["key"]:r["sha"] for r in read(prior/"frozen.json")["records"]}
    records=[]
    for i,row in enumerate(rows):
        k=row["key"]
        f=images/(k+".png")
        require(digest(f)==row["rgb"],"RGB drift")
        with Image.open(f) as img:
            y=segment(model,name,np.asarray(img.convert("RGB")))
        require(y.shape==(H,W) and y.dtype==np.uint8 and y.max()<8,"Invalid mask")
        changed=0
        if name=="paired12":
            ref=prior/(k+".npz")
            require(digest(ref)==frozen[k],"Prior R13 map")
            with np.load(ref,allow_pickle=False) as old:
                changed=int(np.count_nonzero(old["pred"][3,0]!=y))
        with (OUT/name/(k+".npy")).open("xb") as s:
            np.save(s,y,allow_pickle=False)
        records.append(dict(key=k,sha=sha256(y.tobytes()).hexdigest(),changed=changed))
        if i%12==0:
            print(name,i+1,len(rows),flush=True)
    return records


def collect(job):
    item,root,gt=job
    truth,sha=label(root,gt)
    keep=truth<8
    h=[]
    for name in ARMS:
        pred=np.load(OUT/name/(gt["id"]+".npy"),allow_pickle=False)
        require(sha256(pred.tobytes()).hexdigest()==item[name]["sha"],"Prediction drift")
        h.append(np.bincount(truth[keep].astype(np.int64)*8+pred.ravel()[keep],
                             minlength=64).reshape(8,8))
    return h,sha


def run(opt):
    rows=[r for r in manifest() if r["part"]=="heldout"]
    require(digest(opt.weights)==STAGE1 and len(rows)==373,"Inputs")
    n=opt.workers
    OUT.mkdir(parents=True,exist_ok=False)
    for a in ARMS:
        (OUT/a).mkdir()
    save(OUT/"protocol.json",dict(code=digest(__file__),rows=rows,checkpoint=STAGE1,lora=LORA,
          arms=ARMS,workers_per_arm=n,layout=layout("c4_index"),order=[0,2,1,3],support=683,
          reference=digest(OUT.parents[1]/"round13/factor/frozen.json"),
          scope="Dense C4 and indexed FP32 support-limited fusion, no calibration, no text."))
    with ProcessPoolExecutor(2*n) as pool:
        jobs=[(a,opt.weights,opt.images,rows[j::n]) for j in range(n) for a in ARMS]
        result={a:{} for a in ARMS}
        for task,records in zip(jobs,pool.map(worker,jobs)):
            result[task[0]].update({r["key"]:r for r in records})
    keys=[r["key"] for r in rows]
    objects=[{a:result[a][k] for a in ARMS} for k in keys]
    save(OUT/"frozen.json",dict(protocol=digest(OUT/"protocol.json"),records=objects))
    print("Frozen",sum(r["paired12"]["changed"] for r in objects),"different pixels",flush=True)
    truth={r["id"]:r for r in split("heldout")}
    with ProcessPoolExecutor(n) as pool:
        h,g=zip(*pool.map(collect,[(r,opt.labels,truth[k]) for k,r in zip(keys,objects)]))
    with (OUT/"paired.npz").open("xb") as f:
        np.savez_compressed(f,ids=keys,arms=ARMS,hist=np.stack(h),gt_sha=g,groups=[r["group"] for r in rows])
    print("Scored",len(h),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--labels",type=Path,default=Path("/root/autodl-tmp/data_extra/SPAN8_PREP"))
    p.add_argument("--workers",type=int,default=4)
    run(p.parse_args())
