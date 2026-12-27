"""Frozen image-only I2 x I3 factorial. Five one-view outcomes share 18 base calls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import time

from study_inference import ROOT, SemanticEngine, sha, np
from study_controls import ReadTrace, STARTS
from seam_core import centrality

POLICIES = ("reuse", "medoid", "outlier")
MANIFEST = ROOT/"runs/round5/dense/inputs.json"


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, allow_nan=False, indent=2)


class Representatives:
    """One real token per 8x4 tile. Squared distortion = variance + centroid distance."""
    def __init__(self, engine):
        self.engine = engine
        r = engine.model.memory_bank.sparse_retriever
        self.original = r.retrieve
        r.retrieve = self.retrieve
        self.trace = ReadTrace(engine, "round6")
        self.rows = engine.torch.arange(400, device="cuda")*1024//400
        engine.model.register_forward_hook(self.capture)

    def reset(self, policy):
        self.policy = policy
        self.trace.reset()
        self.views, self.cache, self.distortion = [], {}, []
        self.calls = 0

    def capture(self, module, args, outputs):
        if args[0] != (self.calls % 9 if self.calls < 18 else 9):
            raise ValueError("Unexpected semantic forward order")
        self.calls += 1
        if self.calls <= 18:
            self.views.append(outputs[0][0].float().index_select(1,self.rows)[:,:,::2].softmax(0))

    def disagreement(self):
        if self.calls != 18:
            raise ValueError("Decision must precede all candidate views")
        total = self.rows.new_zeros(2048).float()
        n = np.zeros(2048)
        for i in range(9):
            sl = slice(192*i,192*i+512)
            total[sl] += .5*(self.views[i]-self.views[17-i]).abs().sum(0).mean(0)
            n[sl] += 1
        self.views.clear()
        return total.cpu().numpy()/n

    def retrieve(self, **kw):
        slot = len(self.trace.lengths)
        f,t = map(int,re.search(r"_f(\d+)_p(\d+)_",kw["memory_id"]).groups())
        prev = f-(self.engine.model.memory_bank.num_maskmem-t)
        # All five counterfactuals use the same forward-direction context.
        key = (8 <= slot < 16,prev)
        x = kw["memory_tokens"]
        if key in self.cache:
            idx,stats = self.cache[key]
            stats = replace(stats,cache_hit=True,memory_id=kw["memory_id"])
        else:
            _,_,idx,stats = self.original(**kw)
            if len(idx)!=128 or x.shape[0]!=4096 or not 0<=prev<9:
                raise ValueError("Unexpected memory shape")
            z = x.float().reshape(4096,-1)
            if self.policy!="reuse":
                blocks = z.reshape(8,8,16,4,-1).transpose(1,2).reshape(128,32,-1)
                d = (blocks-blocks.mean(1,keepdim=True)).square().sum(2)
                pos = d.argmin(1) if self.policy=="medoid" else d.argmax(1)
                tile = self.engine.torch.arange(128,device=x.device)
                idx = ((tile//16*8+pos//4)*64 + tile%16*4+pos%4).sort().values
            self.cache[key] = idx,stats
            # Compare all selectors with the same unrestricted nearest-representative loss.
            q = z.index_select(0,idx)
            dist = z.square().sum(1)[:,None]+q.square().sum(1)[None,:]-2*(z@q.T)
            self.distortion.append(dist.amin(1).clamp_min(0).mean()/z.var(0,unbiased=False).sum().clamp_min(1e-8))
        return x.index_select(0,idx),kw["pos_tokens"].index_select(0,idx),idx,stats


def choose(rt,base,coverage,tv):
    cols = np.arange(-128,128)%2048
    q = np.zeros((len(STARTS),2048))
    for i,x in enumerate(STARTS):
        q[i,(x+np.arange(512))%2048] = centrality(512)
    q = q[:,cols]
    gain = q/(np.asarray(coverage).reshape(-1,2048).mean(0)[cols]+q)
    scores = dict(joint=gain@tv[cols], geometry=gain.sum(1), disagreement=q@tv[cols])
    order = sorted(range(len(STARTS)),key=lambda i:abs(STARTS[i]-1792))
    plans = {k:int(STARTS[max(order,key=lambda i:v[i])]) for k,v in scores.items()}
    plans["center"] = 1792
    plans["adaptive"] = int(rt.choose(rt.risk_cuda(base),list(STARTS),512,1,min_separation=128)[0][0])
    return plans, {k:v.tolist() for k,v in scores.items()}


def worker(job):
    tasks,root = job
    os.environ.setdefault("PIERS_WEIGHTS_ROOT",str(ROOT.parent/"weights"))
    engine = SemanticEngine(ROOT,"i2",0,{"mode":"class_aware"})
    sampler = Representatives(engine)
    for j,(policy,row) in enumerate(tasks):
        key = row["image_id"]
        path = Path(row["path"])
        if sha(path)!=row["input_sha256"]:
            raise ValueError(f"Input mismatch {key}")
        out = root/policy
        sampler.reset(policy)
        def probe(base,label,extras,observe,online,result):
            coverage = engine.rt.base_coverage()
            tv = sampler.disagreement()
            plans,scores = choose(engine.rt,base,coverage,tv)
            pred = {"base":online.astype(np.float16).argmax(0).astype(np.uint8)}
            for x in STARTS:
                patch = observe(0,x)
                p,y,_ = engine.rt.fuse_cuda(base,label,[patch],coverage)
                a = p.astype(np.float16).argmax(0).astype(np.uint8)
                outside = (np.arange(2048)-x)%2048>=512
                if not np.array_equal(a[:,outside],pred["base"][:,outside]):
                    raise ValueError("Outside-view prediction changed")
                pred[str(x)] = a
            with (out/f"{key}.npz").open("xb") as f:
                np.savez_compressed(f,**pred)
            return dict(extra_calls=5,plans=plans,scores=scores,mean_tv=float(tv.mean()))
        _,_,audit = engine.predict(path,project_on_device=True,observation_probe=probe)
        engine.torch.cuda.synchronize()
        trace = sampler.trace.summary(1024,5)
        if (audit["ground_truth_reads"] or audit["weights_updated"] or engine.audit["fallbacks"]
                or audit["forward_calls"]!=18 or sampler.calls!=23 or len(sampler.cache)!=17
                or trace["tokens"]!=sampler.trace.lengths):
            raise ValueError("Budget or history mismatch")
        audit.update(image_id=key,input_sha256=row["input_sha256"],policy=policy,
                     physical_forwards=sampler.calls,per_one_view_forwards=19,trace=trace,
                     all_memory_audit=dict(engine.audit),unique_blocks=len(sampler.cache),
                     distortion=float(engine.torch.stack(sampler.distortion).mean()),
                     predictions_sha256=sha(out/f"{key}.npz"))
        save(out/f"{key}.json",audit)
        if j%10==0:
            print(policy,key,j,len(tasks),audit["offline_probe"]["plans"],flush=True)
    return len(tasks)


def run(args):
    rows = json.loads(args.inputs.read_text())
    if args.limit:
        rows = rows[:args.limit]
    keys = [r["image_id"] for r in rows]
    if (not 0<len(keys)<=100 or len(set(keys))!=len(keys) or args.workers<1 or args.limit<0
            or not all(re.fullmatch(r"[\w-]+",k) for k in keys)):
        raise ValueError("Invalid inputs or workers")
    root = args.out.resolve()
    root.mkdir(parents=True,exist_ok=False)
    for name in POLICIES:
        (root/name).mkdir()
    tasks = [(name,row) for row in rows for name in POLICIES]
    n = min(args.workers,len(tasks))
    save(root/"protocol.json",dict(code=sha(Path(__file__)),inputs=sha(args.inputs),
         engine=sha(ROOT/"scripts/piers/full_model_semantic.py"),ids=keys,
         hashes=[r["input_sha256"] for r in rows],workers=n,policies=POLICIES,starts=STARTS,
         primary=["medoid/base - reuse/base","joint - center","joint - uniform expectation"],
         seam_each_side=128,uniform="mean confusion over five equally probable choices"))
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=n) as pool:
        total = sum(pool.map(worker,[(tasks[j::n],root) for j in range(n)]))
    if total!=len(tasks):
        raise ValueError("Incomplete inference")
    save(root/"complete.json",dict(sequences=total,wall_s=time.monotonic()-start,
                                   protocol=sha(root/"protocol.json")))
    print("DONE",total,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,default=MANIFEST)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
