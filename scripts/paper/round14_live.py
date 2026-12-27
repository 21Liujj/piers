"""Single-process cold-model-excluded A800 timing with no cached detections."""
import argparse
import gc
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
from round14_fuse import (prepare14,apply14,posterior14,choose14,CLASSES,ROOT,read,digest,require)
from round13_indoor import STAGE1,save
from round13_timing import compute_pids

DINO="46a92be64618d2fbf64da39e644dd9b9fa0fe6ec176caaf7162dd7b87db4bf99"
SAM="6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38"
OUT=ROOT/"runs/round14/live"
ARMS={"d18":["d18","d18_text"],"s18":["s18","s18_text"],
      "o12":["o12","o12_macro","o12_text","o12_top2","o12_macro_text","o12_macro_top2"]}


def detector(opt):
    sys.path.insert(0,str(ROOT/"third_party/grounded_sam2"))
    from piers_ljj.text.grounded_adapter import GroundedConfig
    from piers_ljj.workers.entry import _build_hf_backend
    require(digest(opt.dino/"pytorch_model.bin")==DINO and digest(opt.sam)==SAM,"Detector weights")
    cfg=GroundedConfig(grounding_model_id=str(opt.dino),sam2_cfg="configs/sam2.1/sam2.1_hiera_s.yaml",
        sam2_ckpt=str(opt.sam),device="cuda",dtype="bf16",box_thr=.35,text_thr=.25,local_files_only=True)
    return cfg,*_build_hf_backend(cfg,"cuda")


def generate(model,rgb,k,classes):
    from piers_ljj.text.grounded_adapter import run_fov_text_branch
    cfg,dino,sam=model
    queries=[dict(image_id=k,query_id=k+":indoor:"+str(c),raw_text=CLASSES[c],
                  ontology=dict(map13=c,relation="exact")) for c in classes]
    views=[dict(view_id=f"v{i:03}",x_start=x,y_start=0,win_w=512,win_h=512)
           for i,x in enumerate((0,256,512,768))]
    boxes,masks=[],[]
    class View:
        enc=None

        def set_image(self,pil):
            if self.enc is None:
                self.enc=sam.set_image(pil)
            return self.enc

        def predict_boxes(self,enc,b):
            return sam.predict_boxes(enc,b)
    before=sam.n_enc
    for v in views:
        cols=(v["x_start"]+np.arange(512))%1024
        pil=Image.fromarray(rgb[:,cols])
        backend=(dino,View())
        for q in queries:
            result=run_fov_text_branch(pil,q["raw_text"],cfg,backend)
            for j,c in enumerate(result["candidates"]):
                m=np.zeros((512,1024),bool)
                m[:,cols]=np.asarray(c.mask,bool)
                boxes.append(dict(id=q["query_id"]+":"+v["view_id"]+":"+str(j),query_id=q["query_id"],
                    fov_id=v["view_id"],detector_score=c.detector_score,sam_quality=c.sam_quality,
                    phrase=str(c.phrase),local_box=list(c.box_xyxy),ontology=q["ontology"],mask_index=len(masks)))
                masks.append(m)
    meta=dict(image_id=k,shape=[512,1024],fovs=views,queries=queries,candidates=boxes)
    return meta,np.stack(masks) if masks else np.zeros((0,512,1024),bool),sam.n_enc-before


def legacy(s,rgb):
    from utils import tools
    original=tools.merge_width_scatter_np
    data=[]
    def capture(*args,**kwargs):
        result=original(*args,**kwargs)
        raw=result[0]
        data.append(raw/np.maximum(raw.sum(0,keepdims=True),1e-8))
        return result
    b=BytesIO()
    Image.fromarray(rgb).save(b,format="BMP")
    b.seek(0)
    tools.merge_width_scatter_np=capture
    try:
        _,y,rep=s.predict(b)
    finally:
        tools.merge_width_scatter_np=original
    require(len(data)==1 and rep["forward_calls"]==18,"Legacy path")
    return data[0],y


def run(opt):
    require(not compute_pids(),"Another GPU process")
    import torch
    from indoor_matched_semantic import IndoorSemanticEngine
    from round13_transfer import Posterior
    require(digest(opt.weights)==STAGE1,"Semantic model")
    ck=ROOT/"runs/round13/timing/protocol.json"
    if not ck.exists():
        ck=ROOT/"results/round13/timing/protocol.json"
    protocol=read(ck)
    rows=protocol["rows"][1:]
    require(len(rows)==13 and protocol["warm"]==2,"Need one warmup and twelve timed images")
    if opt.family=="o12":
        semantic=Posterior(opt.weights)
        engine=semantic.engine
    else:
        engine=IndoorSemanticEngine(opt.weights,"dense" if opt.family=="d18" else "i2",0)
    cfg=prepare14()
    backend=None
    cuda=torch.cuda
    cuda.synchronize()
    mine=compute_pids()
    require(len(mine)==1,"Exclusive device")
    OUT.mkdir(parents=True,exist_ok=True)
    for name in ARMS[opt.family]:
        output=OUT/(name+".json")
        if output.exists():
            old=read(output)
            require(old["code"]==digest(Path(__file__)) and old["fuse"]==digest(Path(__file__).with_name("round14_fuse.py")),"Changed source")
            continue
        text=name.endswith(("text","top2"))
        if text and backend is None:
            backend=detector(opt)
        gc.collect()
        cuda.empty_cache()
        detail=[]
        for i,r in enumerate(rows):
            k=r["key"]
            file=opt.images/(k+".png")
            require(digest(file)==r["rgb"] and mine==compute_pids(),"RGB or GPU mismatch")
            cuda.synchronize()
            cuda.reset_peak_memory_stats()
            t0=time.perf_counter()
            with Image.open(file) as im:
                rgb=np.asarray(im.convert("RGB"))
            with torch.no_grad():
                if opt.family=="o12":
                    p,y,_=semantic.export(rgb,"c4_index")
                else:
                    p,y=legacy(engine,rgb)
                p,y=posterior14(p,y,"macro" in name)
                cuda.synchronize()
                t1=time.perf_counter()
                calls,encodes,boxes=0,0,0
                classes=[]
                t2=t1
                if text:
                    classes=choose14(p,y,name.endswith("top2"))
                    meta,masks,encodes=generate(backend,rgb,k,classes)
                    calls=4*len(classes)
                    boxes=len(masks)
                    cuda.synchronize()
                    t2=time.perf_counter()
                    y=apply14(cfg,meta,masks,p,y,name.endswith("top2"))
                cuda.synchronize()
                t3=time.perf_counter()
            require(mine==compute_pids() and y.dtype==np.uint8 and y.shape==(512,1024),"Timing integrity")
            row=dict(key=k,warm=i==0,ms=1000*(t3-t0),semantic_ms=1000*(t1-t0),
                text_ms=1000*(t2-t1),fusion_ms=1000*(t3-t2),tokens=sum(engine.trace),
                peak_mib=cuda.max_memory_allocated()/2**20,reserved_mib=cuda.max_memory_reserved()/2**20,
                dino=calls,sam=encodes,boxes=boxes,classes=classes,sha=sha256(y.tobytes()).hexdigest())
            detail.append(row)
            print(name,i,round(row["ms"]),round(row["peak_mib"]),boxes,flush=True)
            del p,y
            if text:
                del masks,meta
        save(output,dict(code=digest(Path(__file__)),fuse=digest(Path(__file__).with_name("round14_fuse.py")),
          name=name,rows=detail,protocol=digest(ck),torch=str(torch.__version__),gpu=cuda.get_device_name(),
          semantic=STAGE1,dino=DINO if text else "",sam=SAM if text else ""))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family",choices=ARMS)
    for field in ("weights","images","sam","dino"):
        parser.add_argument("--"+field,type=Path,required=True)
    run(parser.parse_args())
