"""Compose the inference-only Q,V updates, fold the decoder and remove inactive heads."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from round11_active import ROOT, manifest, read, require, digest
from round11_deploy import CONFIG, PackedStream, compact_decoder, file_sha
from round11_lite import Stream, architecture, count, save

OUT=ROOT/"runs/round11/merge"
FILES=["merge","fold","lite","deploy"]


def sources():
    return {n:digest(Path(__file__).with_name("round11_"+n+".py")) for n in FILES}


def merge(torch,model):
    from round11_fold import fold_model
    require(not model.training,"Inference only")
    before=architecture(model)
    compact_decoder(torch,model)
    info=fold_model(model.eval())
    dims=[]
    for block in model.sam_model.image_encoder.trunk.blocks:
        q=block.attn.qkv
        require(type(q).__name__=="_LoRA_qkv" and q.dim==q.qkv.in_features
                and q.qkv.out_features>=2*q.dim and q.qkv.weight.dtype==torch.float32,
                "Unexpected adapter structure")
        # Mirror the actual slices in _LoRA_qkv.forward, including transition blocks.
        w=q.qkv.weight
        for where,a,b in [(slice(0,q.dim),q.linear_a_q,q.linear_b_q),
                          (slice(-q.dim,None),q.linear_a_v,q.linear_b_v)]:
            require(a.bias is b.bias is None and a.out_features==b.in_features==4,"Unexpected rank")
            w[where].copy_((w[where].cpu().double()+b.weight.cpu().double()@a.weight.cpu().double()).to(w))
        dims.append([q.dim,q.qkv.out_features])
        block.attn.qkv=q.qkv
    model.encoder.w_As.clear()
    model.encoder.w_Bs.clear()
    after=architecture(model)
    removed=sum(16*d[0] for d in dims)
    require(before["parameters"]-after["parameters"]==4394033+197120+removed and len(dims)>0,
            "Unexpected parameter savings")
    return dict(dims=dims,adapter_parameters_removed=removed,decoder=info,
                before=before,composed_fp=after,linear_calls_removed_per_window=4*len(dims))


def export():
    OUT.mkdir(exist_ok=False,parents=True)
    stream=Stream()
    with stream.t.no_grad():
        info=merge(stream.t,stream.model)
    stream.set_precision("bf")
    file=OUT/"weights.pt"
    with file.open("xb") as f:
        stream.t.save(stream.model.state_dict(),f)
    info.update(sha256=file_sha(file),file_bytes=file.stat().st_size,sources=sources(),
                checkpoint=stream.engine.checkpoint_sha256,packed=architecture(stream.model))
    save(OUT/"export.json",info)
    print(info["packed"],info["sha256"],flush=True)


def load(file,sha):
    require(file_sha(file)==sha,"Wrong weight digest")
    sys.path.insert(0,str(ROOT/"experiments/paper20261109/runtime"))
    import run_i3_semantic as runtime
    torch=runtime.torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    runtime.cv2.setNumThreads(0)
    runtime.v.setup_seed(1234)
    torch.backends.cudnn.benchmark=False
    sam=runtime.v.build_sam2(CONFIG,None,device=torch.device("cpu"))
    model=runtime.v.OmniSAM_adapt(sam,num_classes=13,num_maskmem=9).eval()
    with torch.no_grad():
        merge(torch,model)
    model.load_state_dict(torch.load(file,map_location="cpu",weights_only=True),strict=True,assign=True)
    require(all(p.dtype==torch.bfloat16 for p in model.parameters()),"Unexpected weight precision")
    return PackedStream(torch,model.eval())


def worker(job):
    rows,sha=job
    stream=load(OUT/"weights.pt",sha)
    records=[]
    for i,row in enumerate(rows):
        file=Path(row["path"])
        require(digest(file)==row["rgb"],"Image changed")
        pred=stream.run(file,10)
        dest=OUT/(row["key"]+".npz")
        with dest.open("xb") as f:
            np.savez_compressed(f,bf10=pred)
        records.append(dict(key=row["key"],sha=digest(dest),calls=10,tokens=count(10)))
        if not i%10:
            print("merge",i+1,len(rows),row["key"],flush=True)
    return records


def infer(n):
    rows=manifest(ROOT/"runs/round10")
    exp=read(OUT/"export.json")
    require(exp["sources"]==sources() and all(r["checkpoint"]==exp["checkpoint"] for r in rows),
            "Re-export required")
    save(OUT/"protocol.json",dict(rows=rows,workers=n,export=digest(OUT/"export.json"),
         bootstrap=10000,seed=1234,primary="Composed Q,V and compact heads vs folded bf10. "
         "Pooled native full mIoU. Same 10 windows and memory. No labels."))
    with ProcessPoolExecutor(max_workers=n) as pool:
        records=sum(pool.map(worker,[(rows[j::n],exp["sha256"]) for j in range(n)]),[])
    require(len(records)==len(rows),"Incomplete")
    save(OUT/"frozen.json",dict(records=records,protocol=digest(OUT/"protocol.json")))
    print("Frozen",len(records),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["export","infer","predict"])
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--weights",type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--image",type=Path)
    parser.add_argument("--output",type=Path)
    opt=parser.parse_args()
    if opt.stage=="export":
        export()
    elif opt.stage=="infer":
        infer(opt.workers)
    else:
        require(opt.weights and opt.sha256 and opt.image and opt.output,"Supply weights, sha256, image, output")
        pred=load(opt.weights,opt.sha256).run(opt.image,10)
        with opt.output.open("xb") as dest:
            Image.fromarray(pred).save(dest,format="PNG")
        print(file_sha(opt.output))
