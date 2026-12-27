"""Replay three R11 probabilities for joint decisions. No labels or new model fit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
import numpy as np
from PIL import Image
from round11_active import ROOT, digest, require, read, manifest
from round11_lite import plan, count, Stream, save
from round11_cyclic import Cyclic, layout

OUT=ROOT/"runs/round12/streams"
R11=ROOT/"runs/round11"
ARMS=["fp18","ring10","index10"]


def sources():
    return {n:digest(Path(__file__).with_name(n+".py")) for n in (
        "round12_streams","round11_lite","round11_cyclic","round11_q8","round11_deploy","round11_orbit")}


def probabilities(runner,rgb,arm):
    from round11_orbit import periodic
    original=arm=="fp18"
    if original:
        s=runner
        starts=plan(18)
        image=np.array(Image.fromarray(rgb).resize((4096,1024),Image.Resampling.BICUBIC))
    else:
        s=runner.obj
        starts=layout(arm)
        image=periodic(rgb)
        runner.pending=[]
        runner.index=arm=="index10"
        runner.rotations=0
        runner.indices=None
    m=len(starts)//2
    torch=s.t
    x=torch.from_numpy(image).permute(2,0,1).contiguous().float().div(255)
    x=((x-s.engine.mean)/s.engine.std).cuda()
    s.vol=[]
    for k in ("calls","fallbacks","max_tokens"):
        s.engine.audit[k]=0
    out=torch.zeros((13,400,2048),device="cuda",dtype=torch.float32)
    ctx=nullcontext() if original else torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=True)
    with torch.no_grad(),ctx:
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
            out[:,:,start:start+length]+=prob[:,:,:length]
            if length<512:
                out[:,:,:512-length]+=prob[:,:,length:]
            del prob
    s.bank._init_output_dict_source()
    s.cache={}
    require([v[0] for v in s.vol]==[128*f for f in range(1,m)]*2 and
            s.engine.audit["calls"]==2*(m-1) and not s.engine.audit["fallbacks"],"Memory budget")
    if not original:
        require(runner.rotations==8*(m-1) and not runner.pending,"Rotary path")
    out.div_(out.sum(0))
    require(bool(torch.isfinite(out).all()),"Invalid probabilities")
    return out.half().cpu().numpy()


def worker(job):
    rows,fp,sha,refs=job
    runner=Stream() if fp else Cyclic(R11/"lite_probe_bf/q8.pt",sha)
    records=[]
    for j,r in enumerate(rows):
        k=r["key"]
        path=Path(r["path"])
        require(digest(path)==r["rgb"] and (not fp or runner.engine.checkpoint_sha256==r["checkpoint"]),k)
        with Image.open(path) as f:
            rgb=np.array(f.convert("RGB"))
        require(rgb.shape==(400,2048,3),"Dimensions")
        src="lite" if fp else "cyclic"
        ref=R11/src/(k+".npz")
        require(digest(ref)==refs[src][k],"Unverified R11 archive")
        tmp=OUT/"tmp"/(k+".npy")
        data={} if fp else {"fp18":np.load(tmp,allow_pickle=False)}
        with np.load(ref) as old:
            for arm in (ARMS[:1] if fp else ARMS[1:]):
                p=probabilities(runner,rgb,arm)
                require(np.array_equal(p.argmax(0),old[arm]),"Different R11 map "+k+" "+arm)
                data[arm]=p
        if fp:
            with tmp.open("xb") as f:
                np.save(f,data["fp18"])
        else:
            file=OUT/(k+".npz")
            with np.load(R11/"lite"/(k+".npz")) as maps:
                require(np.array_equal(data["fp18"].argmax(0),maps["fp18"]),"Intermediate FP18 changed")
            with file.open("xb") as f:
                np.savez(f,**data)
            records.append(dict(key=k,sha=digest(file),calls=38,tokens=count(18)+2*count(10),
                                changed_pixels=[0,0,0]))
        if j%5==0:
            print(src,j+1,len(rows),k,flush=True)
    return records


def run(n):
    rows=[r for r in manifest(ROOT/"runs/round10") if r["part"]=="dense"]
    require(len(rows)==100 and 1<=n<=100,"Cohort")
    refs={k:{r["key"]:r["sha"] for r in read(R11/k/"frozen.json")["records"]} for k in ("lite","cyclic")}
    sha=read(R11/"cyclic/protocol.json")["sha256"]
    OUT.mkdir(exist_ok=False,parents=True)
    (OUT/"tmp").mkdir()
    save(OUT/"protocol.json",dict(arms=ARMS,rows=rows,sources=sources(),workers=n,sha256=sha,
        references={k:digest(R11/k/"frozen.json") for k in refs},shape=[13,400,2048],dtype="float16",
        scope="R11 DensePASS development images. Frozen text evidence will be used after stream replay. "
              "No training, no labels. Independent checks against the stored argmax of each arm."))
    for fp in (True,False):
        with ProcessPoolExecutor(max_workers=n) as pool:
            records=sum(pool.map(worker,[(rows[j::n],fp,sha,refs) for j in range(n)]),[])
    require(len(records)==100,"Incomplete")
    save(OUT/"frozen.json",dict(protocol=digest(OUT/"protocol.json"),records=records))
    print("Frozen",len(records),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=6)
    run(parser.parse_args().workers)
