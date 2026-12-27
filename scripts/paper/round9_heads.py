"""Cross-fitted-by-location SynPASS supervision for the seam. Independent repeated frames.

All four controls use the same geometry, parameter count, batches and seeds.
Base-only does not use TV, text or any feature from the extra view.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import round9_fusion as f
from round9_fusion import ROOT, COLS, DIST, read, save, sha

R = ROOT/"runs/round9"
OUT = R/"heads"
OLD = f.ARMS
HEADS = ("base_fit","center_fit","equal_fit","paired_fit")
SEEDS = (1234,2345,3456)


def manifest():
    folder = R/"repeat"
    info = read(folder/"protocol.json")
    frozen = read(folder/"complete.json")
    if frozen["protocol"]!=sha(folder/"protocol.json") or info["model"]!=sha(R/"fusion/model.json"):
        raise ValueError("Changed repeat protocol")
    items = {r["key"]:r for r in frozen["records"]}
    repeat = [dict(**r,meta=items[r["image_id"]]) for r in info["rows"]]
    rows = f.manifest()
    fit = {r["route"] for r in rows if r["part"]=="fit"}
    test = {r["route"] for r in rows if r["part"]=="syn"}
    if (fit & test or test!={r["route"] for r in repeat} or len(repeat)!=80
            or len({r["pixels"] for r in rows+repeat if r["part"]!="dense"})!=246
            or len({r["meta"]["ckpt"] for r in rows+repeat})!=1
            or any(r["meta"]["calls"]!=19 or sum(r["meta"]["tokens"])!=10240 for r in repeat)):
        raise ValueError("Cohort mismatch")
    return rows + repeat


def geometry():
    y = np.broadcast_to((np.arange(400)[:,None]+.5)/400,(400,512))
    x = np.broadcast_to((np.arange(512)[None,:]-255.5)/256,y.shape)
    return np.stack([x,abs(x),2*y-1,np.cos(np.pi*y),np.sin(np.pi*y)],-1).astype("f")


def example(job):
    row, gt = job
    if row["part"]!="fit":
        raise ValueError("Fit-only sample")
    _,p,q = f.evidence(row)
    y = f.label(gt)[:,COLS]
    a,b = np.where(y!=255)
    rng = np.random.default_rng(int(row["image_id"][5:])+1234)
    k = rng.choice(len(a),min(len(a),8192),replace=False)
    c = (a[k]*400//1024,b[k])
    return (np.column_stack([p[:,*c].T,q[:,*c].T,geometry()[c]]),y[a[k],b[k]])


def features(x,mode):
    import torch
    p,q = x[:,:13],x[:,13:26]
    if mode=="base_fit":
        q = p
    elif mode=="center_fit":
        p = q
    elif mode=="equal_fit":
        p = q = (p+q)*.5
    elif mode!="paired_fit":
        raise ValueError("Unknown head")
    return torch.cat([torch.log1p(99*p),torch.log1p(99*q),x[:,26:]],1), ((p+q)*.5+.001).log()


def head():
    from torch import nn
    return nn.Sequential(nn.Linear(31,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,13))


def train():
    rows = [r for r in manifest() if r["part"]=="fit"]
    gt = f.truth(rows,True)
    OUT.mkdir(exist_ok=False)
    save(OUT/"protocol.json",dict(source=sha(Path(__file__)),compiler=sha(Path(f.__file__)),
        routes=[r["route"] for r in rows],seeds=SEEDS,heads=HEADS,steps=1200,batch=4096,
        primary="paired_fit-equal_fit on 128 seam columns per side of repeat, secondary controls all listed",
        weights="inverse sqrt frequency, ratio to median clipped to [0.25,4], training only",
        scope="Supervised SynPASS, all earlier frames are development. Repeated 80 routes use new frames."))
    with ProcessPoolExecutor(max_workers=5) as pool:
        x,y = (np.concatenate(a) for a in zip(*pool.map(example,[(r,gt[r["image_id"]]) for r in rows])))
    import torch
    torch.use_deterministic_algorithms(True)
    x = torch.as_tensor(x,device="cuda")
    y = torch.as_tensor(y.astype(np.int64),device="cuda")
    freq = torch.bincount(y,minlength=13).float()
    w = (freq.median()/freq.clamp_min(1)).sqrt().clamp(.25,4)
    info = {}
    for mode in HEADS:
        feat, prior = features(x,mode)
        for seed in SEEDS:
            torch.manual_seed(seed)
            rng = torch.Generator(device="cuda").manual_seed(seed)
            net = head().cuda()
            opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
            for _ in range(1200):
                ix = torch.randint(len(y),(4096,),device="cuda",generator=rng)
                loss = torch.nn.functional.cross_entropy(prior[ix]+net(feat[ix]),y[ix],weight=w)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            file = OUT/f"{mode}_{seed}.pt"
            torch.save(net.cpu().state_dict(),file)
            info[file.name]=sha(file)
            print(mode,seed,round(loss.item(),4),flush=True)
    save(OUT/"models.json",dict(checksums=info,protocol=sha(OUT/"protocol.json"),counts=freq.tolist(),
                                 weights=w.tolist(),parameters=sum(p.numel() for p in net.parameters())))


def predict():
    import torch
    model = read(OUT/"models.json")
    cfg = read(OUT/"protocol.json")
    if (model["protocol"]!=sha(OUT/"protocol.json") or cfg["source"]!=sha(Path(__file__))
            or cfg["compiler"]!=sha(Path(f.__file__))):
        raise ValueError("Protocol mismatch")
    rows = [r for r in manifest() if r["part"]!="fit"]
    if set(cfg["routes"])&{r["route"] for r in rows}:
        raise ValueError("Leakage")
    nets = {k:[] for k in HEADS}
    for mode in HEADS:
        for seed in SEEDS:
            path = OUT/f"{mode}_{seed}.pt"
            if sha(path)!=model["checksums"][path.name]:
                raise ValueError("Model changed")
            net = head()
            net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
            nets[mode].append(net.eval().cuda())
    g = geometry()
    records,high = [],[]
    old_frozen = read(R/"fusion/frozen.json")
    by_id = {v["key"]:v["sha"] for v in old_frozen["records"]}
    with torch.inference_mode():
        for j,row in enumerate(rows):
            key = row["image_id"]
            repeat = row["part"]=="repeat"
            f.V = R/("repeat" if repeat else "views")
            if repeat:
                # Re-evaluate exactly the frozen R9 view rules, without changing the first outputs.
                f.OUT = OUT/"frozen_repeat"
                f.OUT.mkdir(exist_ok=True)
                ref = f.predict_one((row,read(R/"fusion/model.json")))
                by_id[key] = ref["sha"]
            else:
                f.OUT = R/"fusion"
            src = f.OUT/(key+".npz")
            if sha(src)!=by_id[key]:
                raise ValueError("Legacy head changed")
            with np.load(src) as z:
                masks = dict(z)
            d,p,q = f.evidence(row)
            x = torch.as_tensor(np.concatenate([p.transpose(1,2,0),q.transpose(1,2,0),g],2)
                                .reshape(-1,31),device="cuda")
            for mode,models in nets.items():
                feat,prior = features(x,mode)
                prob = sum((net(feat)+prior).softmax(1) for net in models)
                masks[mode] = prob.argmax(1).byte().cpu().numpy().reshape(400,512)
            file = OUT/(key+".npz")
            with file.open("xb") as stream:
                np.savez_compressed(stream,**masks)
            records.append(dict(key=key,sha=sha(file),part=row["part"],
                                tv=float(d["tv"][:,128:384].mean(dtype=np.float64))))
            if j%50==0:
                print("predicted",j,flush=True)
    for part in ("dense","syn","repeat"):
        order = sorted((r for r in records if r["part"]==part),key=lambda r:(-r["tv"],r["key"]))
        high.extend(r["key"] for r in order[:len(order)//2])
    save(OUT/"frozen.json",dict(records=records,high=high,models=sha(OUT/"models.json")))


def one(job):
    f.V = R/("repeat" if job[0]["part"]=="repeat" else "views")
    f.OUT = OUT
    f.ARMS = OLD+HEADS
    return f.score_image(job)


def summarize(h):
    n = len(h)
    w = np.vstack([np.ones(n),np.random.default_rng(1234).multinomial(n,np.full(n,1/n),10000)])
    scores = {}
    for i,name in enumerate(OLD+HEADS):
        cm = (w@h[:,i]).reshape(-1,13,13)
        t = np.diagonal(cm,axis1=1,axis2=2)
        scores[name] = 100*(t/(cm.sum(1)+cm.sum(2)-t).clip(1)).mean(1)
    delta = {}
    for a in ("learned","switch","paired_fit","base_fit","center_fit","equal_fit"):
        for b in ("legacy","base","cosine","center","base_fit","equal_fit","center_fit"):
            if a!=b:
                d = scores[a]-scores[b]
                delta[a+"-"+b] = [float(d[0]),*np.quantile(d[1:],[.025,.975]).tolist()]
    return dict(n=n,mIoU={k:float(v[0]) for k,v in scores.items()},delta=delta)


def score():
    rows = [r for r in manifest() if r["part"]!="fit"]
    labels = f.truth(rows,False)
    pred = read(OUT/"frozen.json")
    meta = {r["key"]:r for r in pred["records"]}
    result = {}
    for part in ("dense","syn","repeat"):
        items = [r for r in rows if r["part"]==part]
        ids = [r["image_id"] for r in items]
        high = np.isin(ids,pred["high"])
        with ProcessPoolExecutor(max_workers=5) as pool:
            h = np.stack(list(pool.map(one,[(r,meta[k],labels[k]) for k,r in zip(ids,items)])))
        if part!="repeat":
            with np.load(R/"fusion"/f"{part}_paired.npz") as z:
                if not np.array_equal(z["h"],h[:,:len(OLD)]) or not np.array_equal(z["high"],high):
                    raise ValueError("Prior scores changed")
        np.savez_compressed(OUT/f"{part}_paired.npz",h=h,ids=ids,high=high,
                            routes=[r["route"] for r in items],arms=OLD+HEADS)
        block = {k:summarize(h[:,:,j]) for j,k in enumerate(("full","seam128","core32"))}
        block["high_tv_seam128"] = summarize(h[high,:,1])
        result[part]=block
        print(part,block["seam128"]["mIoU"],flush=True)
    save(OUT/"metrics.json",result)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=["train","predict","score"])
    args = p.parse_args()
    {"train":train,"predict":predict,"score":score}[args.stage]()
