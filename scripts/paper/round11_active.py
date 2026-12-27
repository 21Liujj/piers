"""One 2x observation on a frozen R10 ring. No labels, no weight updates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"runs/round11/active"
POLICIES = ["center","entropy","dispersion","balanced_entropy","value"]
ARMS = ["ring","base",*POLICIES,"native","value_equal"]
CANDIDATES = [(x,y) for y in (100,150,200,250,300) for x in range(0,2048,64)]
CENTER = CANDIDATES.index((0,200))
REGIONS = ["full","seam128","core32","interior","opposite128"]
PRECISE = 4.


def require(ok,message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    data=path.read_bytes()
    if path.suffix in (".json",".py"):
        data=data.replace(b"\r\n",b"\n")
    return hashlib.sha256(data).hexdigest()


def manifest(r10):
    rows=[]
    for folder in ("ring","replica"):
        d=r10/folder
        lock=read(d/"frozen.json")
        require(lock["protocol"]==digest(d/"protocol.json"),"R10 protocol changed")
        hashes={r["key"]:r["sha"] for r in lock["records"]}
        for r in read(d/"protocol.json")["rows"]:
            rows.append(dict(key=r["key"],group=r["group"],rgb=r["rgb"],path=r["path"],
                             checkpoint=r["checkpoint"],part=r.get("profile","replica"),
                             folder=folder,reference=hashes[r["key"]]))
    require(len(rows)==len({r["key"] for r in rows})==len({r["group"] for r in rows})==266,
            "Repeated image or site")
    for k,n in (("syn",80),("dense",100),("replica",86)):
        require(sum(r["part"]==k for r in rows)==n,k)
    return rows


def choose(scores):
    require(scores.shape==(4,len(CANDIDATES)) and np.isfinite(scores).all(),"Invalid plan")
    return [CENTER,*scores.argmax(1).tolist()]


def windows():
    xy=np.asarray(CANDIDATES)
    x=(xy[:,0,None]+np.arange(-128,128))%2048
    y=xy[:,1,None]+np.arange(-100,100)
    return x,y


def evidence(torch,views,starts):
    # Normalized angular taper and the variance of the current weighted mean.
    image=torch.zeros((13,400,2048),device=views[0].device)
    second=torch.zeros_like(image)
    a=torch.zeros(2048,device=image.device)
    b=torch.zeros_like(a)
    w=torch.sin((torch.arange(512,device=image.device)+.5)*(np.pi/512)).square()
    for x,v in zip(starts,views):
        k=min(512,2048-x)
        for origin,sl in ((x,slice(0,k)),(0,slice(k,512))):
            if sl.stop==sl.start:
                continue
            dst=slice(origin,origin+sl.stop-sl.start)
            image[:,:,dst]+=v[:,:,sl]*w[sl]
            second[:,:,dst]+=v[:,:,sl].square()*w[sl]
            a[dst]+=w[sl]
            b[dst]+=w[sl].square()
    ne=a.square()/b
    require(bool((ne>1).all()),"Insufficient evidence")
    mu=image/a
    var=(second/a-mu.square()).clamp_min(0)/(ne-1)
    rarity=(mu.mean((1,2))+1/13**2).reciprocal()[:,None,None]
    h=-mu*mu.clamp_min(1e-8).log()
    maps=torch.stack([h.sum(0),var.sum(0),(rarity*h).sum(0),(rarity*var).sum(0)])
    rate=torch.as_tensor(np.sin(np.pi*(np.arange(200)+.5)/200)**2,device=image.device,dtype=mu.dtype)
    col=torch.as_tensor(np.sin(np.pi*(np.arange(256)+.5)/256)**2,device=image.device,dtype=mu.dtype)
    precision=PRECISE*rate[:,None]*col[None,:]
    xx,yy=[torch.as_tensor(t,device=image.device) for t in windows()]
    scores=[]
    # All four selectors use the same taper. Evaluate in chunks to cap memory.
    for x,y in zip(xx.split(16),yy.split(16)):
        alpha=precision/(precision+ne[x][:,None,:])
        scores.append((maps[:,y[:,:,None],x[:,None,:]]*alpha).mean((-2,-1)))
    return mu,ne,precision,torch.cat(scores,dim=1).cpu().numpy()


def worker(rows):
    from PIL import Image
    import round10_ring as ring
    engine=ring.SemanticEngine(ROOT,"i2",0,dict(mode="class_aware"))
    tracker=ring.Representatives(engine)
    model,torch=engine.model,engine.torch
    memory=model.memory_bank
    context={}
    labels={}

    def capture(module,args,outputs):
        # Registered after Representatives.capture, so calls is already incremented.
        if tracker.calls<=9:
            labels[args[0]]=outputs[0].argmax(1).detach()
            if tracker.calls==9:
                context.update({i:v for i,v in memory.output_dict_source["frame_outputs"].items() if i>0})

    model.register_forward_hook(capture)
    starts=ring.PLANS["ring"]
    xx,yy=windows()
    records=[]
    with torch.no_grad():
        for index,row in enumerate(rows):
            key=row["key"]
            src=Path(row["path"])
            ref=ROOT/"runs/round10"/row["folder"]/(key+".npz")
            require(digest(src)==row["rgb"] and engine.checkpoint_sha256==row["checkpoint"]
                    and digest(ref)==row["reference"],"Changed input "+key)
            with Image.open(src) as im:
                raw=np.array(im.convert("RGB"))
                rgb=np.array(im.convert("RGB").resize((4096,1024),Image.Resampling.BICUBIC))
            require(raw.shape==(400,2048,3),"Geometry mismatch")

            def normalize(u):
                t=torch.from_numpy(u).permute(2,0,1).contiguous().float().div(255)
                return ((t-engine.mean)/engine.std).cuda()

            tensor=normalize(rgb)
            context.clear()
            labels.clear()
            views=ring.collect(engine,tracker,tensor,starts)
            require(set(context)==set(range(1,9)) and set(labels)==set(range(9)),"Lost context")
            masks={"ring":ring.merge(torch,views,starts,False),"base":ring.merge(torch,views,starts,True)}
            with np.load(ref) as z:
                require(np.array_equal(masks["base"],z["ring_taper"]) and
                        np.array_equal(masks["ring"],z["ring"]),"Changed R10 base "+key)
            mu,ne,precision,scores=evidence(torch,views,starts)
            ids=choose(scores)
            tracker.views.clear()
            # Plans fixed before ANY candidate is evaluated. All replay the same 8 history slots.
            plan=OUT/(key+"_plan.npz")
            with plan.open("xb") as f:
                np.savez_compressed(f,scores=scores,ids=ids)
            cache={}
            for arm,i in zip(POLICIES+["native"],ids+[ids[-1]]):
                x,y=xx[i],yy[i]
                cx,_=CANDIDATES[i]
                location=(i,arm=="native")
                if location not in cache:
                    memory._init_output_dict_source()
                    memory.output_dict_source={"frame_outputs":dict(context)}
                    if arm=="native":
                        u=(2*(cx-256)+torch.arange(1024,device="cuda"))%4096
                        crop=tensor.index_select(2,u)
                        rr=torch.as_tensor(y,device="cuda")*1024//400
                        cc=torch.arange(128,384,device="cuda")*2
                    else:
                        region=raw[np.ix_(y,x)]
                        crop=normalize(np.array(Image.fromarray(region).resize((1024,1024),Image.Resampling.BICUBIC)))
                        rr=torch.arange(200,device="cuda")*1024//200
                        cc=torch.arange(256,device="cuda")*4
                    pred,*_=model(9,crop.unsqueeze(0).contiguous(),
                                  historical_pseudo_labels={k:v for k,v in labels.items() if k>0})
                    cache[location]=pred[0].float().index_select(1,rr).index_select(2,cc).softmax(0)
                q=cache[location]
                loc=torch.as_tensor(x,device="cuda")
                p=mu[:,int(y[0]):int(y[-1])+1].index_select(2,loc)
                alpha=precision/(precision+ne[loc])
                def combine(w):
                    pred=(p*(1-w)+q*w).half().argmax(0).byte().cpu().numpy()
                    result=masks["base"].copy()
                    result[np.ix_(y,x)]=pred
                    return result
                masks[arm]=combine(alpha)
                if arm=="value":
                    masks["value_equal"]=combine(.5)
            memory._init_output_dict_source()
            calls=len(cache)
            require(tracker.calls==18+calls and tracker.trace.lengths==ring.TOKENS+[1024]*calls
                    and engine.audit["fallbacks"]==0 and engine.audit["max_tokens"]==1024 and
                    len(tracker.cache)==17,"Mismatched physical budget")
            dest=OUT/(key+".npz")
            with dest.open("xb") as f:
                np.savez_compressed(f,**masks)
            records.append(dict(key=key,sha=digest(dest),plan=digest(plan),calls=18+calls,
                                tokens=sum(tracker.trace.lengths)))
            if not index%5:
                print("active",key,index+1,len(rows),flush=True)
    return records


def run(n):
    import round10_ring as ring
    rows=manifest(ROOT/"runs/round10")
    OUT.mkdir(parents=True,exist_ok=False)
    ring.save(OUT/"protocol.json",dict(code=digest(Path(__file__)),rows=rows,workers=n,
        ring_code=digest(Path(ring.__file__)),arms=ARMS,policies=POLICIES,candidates=CANDIDATES,
        seed=1234,bootstrap=10000,precision=PRECISE,regions=REGIONS,protected=[3,4,6,7],
        primary="Full 13-class mIoU, value minus entropy in SynPASS 80, then SynPASS 86 replication.",
        secondary="Transfer DensePASS100, protected classes, fixed seam and interior, ablations.",
        method="R10 ring_taper. One forward, 256x200 canonical crop resized to 1024x1024, "
               "fourfold peak precision assumption. Native arm uses same output area at original scale.",
        cost="18+1 forwards and 10240 memory tokens per active policy. Physical replay deduplicates windows."))
    with ProcessPoolExecutor(max_workers=n) as pool:
        records=sum(pool.map(worker,[rows[i::n] for i in range(n)]),[])
    ring.save(OUT/"frozen.json",dict(protocol=digest(OUT/"protocol.json"),records=records))
    print("Frozen",len(records))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=8)
    run(p.parse_args().workers)
