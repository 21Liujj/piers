"""Original adaptive I3 extension. Hold the S18 image, memory, weights and outputs fixed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np
from round16_visual import ROOT, manifest, require, digest, read, save, CHECKPOINT, trace

OUT=ROOT/"runs/round16/extra"
ARMS=["s18","s19","s20"]


def spec(root):
    prior=root/"round16/visual"
    p=read(prior/"protocol.json")
    runtime=ROOT/"experiments/paper20261109/runtime"
    return dict(code=digest(Path(__file__)),rows=p["rows"],arms=ARMS,
            baseline=digest(prior/"frozen.json"),checkpoint=CHECKPOINT,
            engine=digest(ROOT/"scripts/piers/full_model_semantic.py"),
            helpers={name:digest(runtime/(name+".py")) for name in ("seam_cuda","seam_core")},
            primary="s20 minus s18, 13-class full image mIoU. Exact R16 s18 hard-label baseline. I1 off.",
            secondary="One-view prefix, 128-column seam and correctness transitions. No further forward pass.",
            candidates=[1664,1728,1792,1856,1920],width=512,separation=128)


def worker(rows):
    from study_inference import SemanticEngine
    engine=SemanticEngine(ROOT,"i2",2,dict(mode="class_aware"),strategy="adaptive")
    require(engine.checkpoint_sha256==CHECKPOINT and not engine.model.training,"Checkpoint")
    tokens=[]
    def hook(module,args,kw):
        tokens.append(len(kw["memory"]))
    engine.model.memory_bank.sam_model.memory_attention.register_forward_pre_hook(hook,with_kwargs=True)
    prior=OUT.parent/"visual"
    ref={r["key"]:r["sha"][1] for r in read(prior/"frozen.json")["records"]}
    results=[]
    for j,r in enumerate(rows):
        key=r["key"]
        path=Path(r["path"])
        require(digest(path)==r["rgb"],"Image identity")
        tokens.clear()
        masks=[]
        def inspect(base,label,extras,observe,online,result):
            require(len(extras)==2 and sha256(label.tobytes()).hexdigest()==ref[key],"Different S18")
            plan=engine.rt.choose(engine.rt.risk_cuda(base),[1664,1728,1792,1856,1920],512,1,min_separation=128)[0]
            require(plan==[extras[0][0]],"First proposal is not the one-window policy")
            y=engine.rt.fuse_cuda(base,label,extras[:1],engine.rt.base_coverage())[1]
            masks.extend([label,y,result])
            return None
        _,y,info=engine.predict(path,project_on_device=True,observation_probe=inspect)
        plan=[int(k) for k in info["I3_selected_windows"]]
        require(np.array_equal(y,masks[2]) and info["forward_calls"]==20
                and not engine.audit["fallbacks"] and tokens[:16]==trace("s18") and len(tokens)==18,
                "Memory trace "+str(tokens))
        hashes=[]
        for i,mask in enumerate(masks):
            allowed=np.zeros(2048,bool)
            for x in plan[:i]:
                allowed[(x+np.arange(512))%2048]=True
            require(np.array_equal(mask[:,~allowed],masks[0][:,~allowed]) and
                    mask.dtype==np.uint8 and mask.max()<13,"Change outside windows")
            if i:
                with (OUT/ARMS[i]/(key+".npy")).open("xb") as f:
                    np.save(f,mask,allow_pickle=False)
            hashes.append(sha256(mask.tobytes()).hexdigest())
        results.append(dict(key=key,sha=hashes,plan=plan,extra_tokens=tokens[16:]))
        if j%8==0:
            print(key,j+1,len(rows),plan,tokens[16:],flush=True)
    return results


def run(n):
    rows=manifest(ROOT/"runs/round10")
    p=spec(ROOT/"runs")
    require([r["key"] for r in rows]==[r["key"] for r in p["rows"]],"Different inputs")
    OUT.mkdir(exist_ok=False,parents=True)
    for arm in ARMS[1:]:
        (OUT/arm).mkdir()
    save(OUT/"protocol.json",p)
    with ProcessPoolExecutor(n) as pool:
        jobs=pool.map(worker,[rows[i::n] for i in range(n)])
        by={r["key"]:r for group in jobs for r in group}
    save(OUT/"frozen.json",dict(protocol=digest(OUT/"protocol.json"),
            records=[by[r["key"]] for r in rows],workers=n))
    print("PASS",len(rows),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=8)
    run(parser.parse_args().workers)
