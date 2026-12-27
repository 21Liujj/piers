"""A circular sampling model with two independent nine-view memory sweeps."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from PIL import Image
from round9_i2_rope import ROOT, TOKENS, rows_for, sha, save, np, SemanticEngine, Representatives

OUT = ROOT/"runs/round10/ring"
ARMS = ["line","line_taper","paired","paired_taper","ring","ring_taper"]
GRID = [(2048*i+9)//18 for i in range(18)]
FWD = GRID[::2]
L = list(range(0,1537,192))
PLANS = {"line":L+L[::-1],"paired":FWD+FWD[::-1],
         "ring":FWD+[GRID[(9-2*i)%18] for i in range(9)]}


def describe(starts):
    cols = np.arange(2048)
    dist = np.abs((cols[None,:]-np.array(starts)[:,None]-256+1024)%2048-1024)
    counts = (((cols[None,:]-np.array(starts)[:,None])%2048)<512).sum(0)
    return dict(starts=starts, radius=int(dist.min(0).max()), min_views=int(counts.min()),
                max_views=int(counts.max()), total=int(counts.sum()))


def collect(engine,tracker,tensor,starts):
    torch,model=engine.torch,engine.model
    tracker.reset("reuse")
    for k in ("calls","fallbacks","max_tokens"):
        engine.audit[k]=0
    for j,x in enumerate(starts):
        f=j%9
        if f==0:
            model.memory_bank._init_output_dict_source()
            labels={}
        patch=tensor.index_select(2,(2*x+torch.arange(1024,device="cuda"))%4096)
        pred,*_=model(f,patch.unsqueeze(0).contiguous(),historical_pseudo_labels=labels)
        labels[f]=pred.argmax(1).detach()
    model.memory_bank._init_output_dict_source()
    if (tracker.calls!=18 or tracker.trace.lengths!=TOKENS or len(tracker.cache)!=16
            or engine.audit["fallbacks"] or engine.audit["max_tokens"]!=1024
            or engine.audit["calls"]!=16):
        raise ValueError(("Memory budget changed",engine.audit,tracker.trace.lengths))
    return tracker.views


def merge(torch,views,starts,taper):
    # Numerical pairing for coincident crops matches the original bidirectional average.
    grouped={}
    for x,v in zip(starts,views):
        grouped[x]=v if x not in grouped else (grouped[x]+v)*.5
    if len(grouped) not in (9,18):
        raise ValueError("Unequal multiplicities")
    merged=torch.zeros((13,400,2048),device="cuda")
    w=torch.sin((torch.arange(512,device="cuda")+.5)*(np.pi/512)).square()
    for x,v in grouped.items():
        y=v*w if taper else v
        k=min(512,2048-x)
        merged[:,:,x:x+k]+=y[:,:,:k]
        if k<512:
            merged[:,:,:512-k]+=y[:,:,k:]
    s=merged.cpu().numpy()
    norm=s.sum(0)
    if not np.isfinite(norm).all() or norm.min()<=0:
        raise ValueError("Uncovered longitude")
    return (s/norm).astype(np.float16).argmax(0).astype(np.uint8)


def worker(rows):
    engine=SemanticEngine(ROOT,"i2",0,dict(mode="class_aware"))
    tracker=Representatives(engine)
    torch=engine.torch
    records=[]
    with torch.no_grad():
        for i,r in enumerate(rows):
            key=r["key"]
            path=Path(r["path"])
            if sha(path)!=r["rgb"] or engine.checkpoint_sha256!=r["checkpoint"]:
                raise ValueError("Changed input")
            with Image.open(path) as im:
                rgb=np.array(im.convert("RGB").resize((4096,1024),Image.Resampling.BICUBIC))
            t=(torch.from_numpy(rgb).permute(2,0,1).contiguous().float().div(255)-engine.mean)/engine.std
            tensor=t.cuda()
            pred={}
            for name,starts in PLANS.items():
                vs=collect(engine,tracker,tensor,starts)
                pred[name]=merge(torch,vs,starts,False)
                pred[name+"_taper"]=merge(torch,vs,starts,True)
                tracker.views.clear()
            dest=OUT/(key+".npz")
            with dest.open("xb") as f:
                np.savez_compressed(f,**pred)
            records.append(dict(key=key,sha=sha(dest),calls=54,tokens=27648))
            if not i%4:
                print("three plans",key,i+1,len(rows),flush=True)
    return records


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=8)
    n=parser.parse_args().workers
    rows=rows_for("syn")+rows_for("dense")
    geometry={k:describe(v) for k,v in PLANS.items()}
    if geometry["ring"]["radius"]!=57 or any(g["total"]!=9216 for g in geometry.values()):
        raise ValueError("Circular coverage")
    OUT.mkdir(parents=True,exist_ok=False)
    save(OUT/"protocol.json",dict(rows=rows,arms=ARMS,code=sha(Path(__file__)),workers=n,
        seed=1234,bootstrap=10000,geometry=geometry,per_plan_tokens=TOKENS,
        primary="ring_taper minus line_taper on full image and +/-128 seam, both datasets",
        secondary="Equal vs tapered fusion. Duplicated circular centers vs interleaving. "
                  "Interior and opposite strip detect relocation. Historical exploratory cohorts.",
        assumption="Weighted least squares with precision sin^2(pi*(local_column+.5)/512). "
                   "Uniform circular centers attain the minimax discrete covering radius."))
    print(geometry,flush=True)
    with ProcessPoolExecutor(max_workers=n) as pool:
        records=sum(pool.map(worker,[rows[i::n] for i in range(n)]),[])
    save(OUT/"frozen.json",dict(protocol=sha(OUT/"protocol.json"),records=records))
    print("Frozen",len(records),flush=True)
