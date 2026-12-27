"""Line-level CUDA allocation traces. Measurements of allocation, never latency."""
import argparse
import inspect
import linecache
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image
from round13_indoor import ROOT,Indoor,digest,require,read,save,STAGE1
from round13_timing import compute_pids
from round14_edge import ORDER

OUT=ROOT/"runs/round15/trace"
SOURCE=ROOT/"third_party/effective_omnisam/utils/tools.py"


def repository_path(root,file):
    return root/"round14/edge"/file


def measure(opt):
    import torch
    from indoor_matched_semantic import IndoorSemanticEngine
    name=opt.arm
    require(not compute_pids() and digest(opt.weights)==STAGE1,"Need exclusive GPU and original weights")
    if name=="o12":
        model=Indoor(opt.weights)
        s=model.engine
    else:
        s=IndoorSemanticEngine(opt.weights,"dense" if name=="d18" else "i2",0)
    from utils.tools import merge_width_scatter_np
    cuda=torch.cuda
    merger=inspect.unwrap(merge_width_scatter_np).__code__
    codes={inspect.unwrap(IndoorSemanticEngine.predict).__code__:"legacy",
           merger:"merge",Indoor.circular.__code__:"circular"}
    require(digest(merger.co_filename)==digest(SOURCE),"Different merger")
    p=read(repository_path(ROOT/"runs","protocol.json"))
    reference=read(repository_path(ROOT/"runs","block%d.json"%ORDER.index(name)))
    def infer(file):
        if name!="o12":
            return s.predict(file)[1]
        with Image.open(file) as im:
            return model.predict(np.asarray(im.convert("RGB")),"c4_index")
    def stats():
        return [cuda.memory_allocated(),cuda.max_memory_allocated()]
    def tracer(frame,event,arg):
        if frame.f_code not in codes:
            return None
        if event in ("line","return"):
            where=frame.f_lineno
            code=linecache.getline(frame.f_code.co_filename,where).strip()
            records.append([codes[frame.f_code],where,code,event,*stats()])
            cuda.reset_peak_memory_stats()
        return tracer
    from hashlib import sha256
    results=[]
    cuda.synchronize()
    cuda.empty_cache()
    for j,row in enumerate(p["rows"][:5]):
        file=opt.images/(row["key"]+".png")
        require(digest(file)==row["rgb"],"Input drift")
        records=[]
        cuda.synchronize()
        cuda.reset_peak_memory_stats()
        before=cuda.memory_allocated()
        if j>=2:
            sys.settrace(tracer)
        try:
            y=infer(file)
        finally:
            sys.settrace(None)
        cuda.synchronize()
        h=sha256(y.tobytes()).hexdigest()
        ref=reference["rows"][j]
        require(h==ref["sha"] and row["key"]==ref["key"],"R14 label drift")
        if j<2:
            continue
        peak=max(x[-1] for x in records)
        print(name,j,"peak",peak/2**20,"R14",ref["peak_mib"],flush=True)
        results.append(dict(key=row["key"],sha=h,before=before,peak=peak,records=records))
    save(OUT/(name+".json"),dict(code=digest(__file__),merger=digest(SOURCE),arm=name,
         reference=digest(repository_path(ROOT/"runs","block%d.json"%ORDER.index(name))),
         columns=["function","line","next_statement","event","allocated_bytes","preceding_peak_bytes"],
         rows=results))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",choices=ORDER[:3])
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--images",type=Path,required=True)
    args=parser.parse_args()
    if args.arm:
        measure(args)
    else:
        OUT.mkdir(parents=True,exist_ok=True)
        for name in ORDER[:3]:
            subprocess.run([sys.executable,"-B","-u",__file__,"--arm",name,
                          "--images",str(args.images),"--weights",str(args.weights)],check=True)
