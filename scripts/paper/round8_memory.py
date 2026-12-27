"""PIERS local pooling controls inspired by EfficientTAM. No model retraining or label access."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import time

from study_inference import ROOT,SemanticEngine,sha,np

POLICIES = ("mean","entropy")
TOKENS = [128*i for i in range(1,9)]*2
REFERENCE = ROOT/"runs/round6/vision"
INPUTS = ROOT/"runs/round5/dense/inputs.json"


def save(path,obj):
    with path.open("x") as f:
        json.dump(obj,f,allow_nan=False,indent=2)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def tiles(x):
    # Raster order, 8 rows x 16 columns of disjoint 8x4 tiles.
    return x.float().reshape(8,8,16,4,-1).transpose(1,2).reshape(128,32,-1)


def compress(x,weights):
    return (tiles(x)*weights).sum(1).reshape(128,*x.shape[1:]).to(dtype=x.dtype)


class Pool:
    def __init__(self,engine):
        self.bank = engine.model.memory_bank
        self.torch = engine.torch
        r = self.bank.sparse_retriever
        self.original = r.retrieve
        r.retrieve = self.retrieve
        self.bank.sam_model.memory_attention.register_forward_pre_hook(self.observe,with_kwargs=True)
        engine.model.register_forward_hook(self.forward)

    def reset(self,policy):
        self.policy = policy
        self.pending,self.lengths,self.calls,self.effective = [],[],[],[]
        self.failure = None
        self.seen = set()

    def forward(self,module,args,outputs):
        if len(self.calls)>=18 or args[0]!=len(self.calls)%9:
            raise ValueError("Unexpected model pass")
        self.calls.append(int(args[0]))

    def retrieve(self,**kw):
        # The upstream memory bank can catch selector exceptions and continue with
        # dense tokens. Remember every exception and fail at the attention boundary.
        try:
            return self.pool(**kw)
        except Exception as e:
            self.failure = repr(e)
            raise

    def pool(self,**kw):
        x,p,u = kw["memory_tokens"],kw["pos_tokens"],kw["uncertainty_map"]
        f,t = map(int,re.search(r"_f(\d+)_p(\d+)_",kw["memory_id"]).groups())
        prev = f-(self.bank.num_maskmem-t)
        slot = len(self.lengths)
        if (tuple(kw["spatial_shape"])!=(64,64) or x.shape[:2]!=(4096,1) or p.shape!=x.shape
                or u is None or tuple(u.shape)!=(4096,) or f!=1+slot%8 or prev!=len(self.pending)):
            raise ValueError(f"Unexpected layout or history: {kw['memory_id']}")
        # Retain upstream accounting and its strict shape/fallback checks. Index
        # selection is discarded. Every token participates in the actual read.
        _,_,idx,stats = self.original(**kw)
        if len(idx)!=128 or stats.fallback_used or stats.mask_shape_mismatch:
            raise ValueError("Incompatible sparse memory configuration")
        weights = (tiles(u).softmax(1) if self.policy=="entropy"
                   else u.new_full((128,32,1),1/32,dtype=self.torch.float32))
        # Position includes this read's temporal embedding. Recompute at every use.
        feats,pos = compress(x,weights),compress(p,weights)
        self.pending.append((feats,pos))
        signature = slot//8,prev
        if signature not in self.seen:
            self.effective.append((1/weights.square().sum(1)).mean())
            self.seen.add(signature)
        return feats,pos,None,replace(stats,selection_mode=self.policy+"_pool")

    def observe(self,module,args,kw):
        if self.failure is not None:
            raise RuntimeError(self.failure)
        k = len(self.lengths)
        if k>=16 or len(self.pending)!=k%8+1:
            raise ValueError("Incorrect history count")
        for i,name in enumerate(("memory","memory_pos")):
            actual = kw[name]
            expected = self.torch.cat([v[i] for v in self.pending],0)
            if (actual.shape[0]!=TOKENS[k] or actual.dtype!=expected.dtype
                    or not self.torch.equal(actual,expected) or not self.torch.isfinite(actual).all()):
                raise ValueError(f"Wrong attention {name}, slot {k}")
        self.lengths.append(int(kw["memory"].shape[0]))
        self.pending.clear()

    def audit(self,report):
        m = report["memory_audit"]
        if (self.failure or self.lengths!=TOKENS or len(self.seen)!=16 or self.pending
                or self.calls!=list(range(9))*2 or m["fallbacks"] or m["calls"]!=72
                or report["weights_updated"] or report["ground_truth_reads"]
                or report["forward_calls"]!=18 or report["I3_budget"]!=0):
            raise ValueError((self.failure,self.lengths,self.calls,m))
        return dict(tokens=self.lengths,total=sum(self.lengths),peak=max(self.lengths),
                    verified_features_and_positions=True,reads=m["calls"],unique_blocks=len(self.seen),
                    mean_effective_tile_size=float(self.torch.stack(self.effective).mean()))


def worker(job):
    tasks,folder,checkpoint = job
    os.environ.setdefault("PIERS_WEIGHTS_ROOT",str(ROOT.parent/"weights"))
    engine = SemanticEngine(ROOT,"i2",0,{"mode":"uncertainty_topk"})
    if engine.checkpoint_sha256!=checkpoint:
        raise ValueError("Checkpoint differs from R6")
    pool = Pool(engine)
    for i,(policy,row) in enumerate(tasks):
        path,key = Path(row["path"]),row["image_id"]
        if sha(path)!=row["input_sha256"]:
            raise ValueError(f"Changed input: {key}")
        pool.reset(policy)
        prob,_,audit = engine.predict(path,project_on_device=True)
        trace = pool.audit(audit)
        if not np.isfinite(prob).all() or tuple(prob.shape)!=(13,400,2048):
            raise ValueError("Unexpected model prediction")
        dest = folder/policy/f"{key}.npz"
        with dest.open("xb") as f:
            np.savez_compressed(f,base=prob.argmax(0).astype(np.uint8))
        audit.update(policy=policy,image_id=key,input_sha256=row["input_sha256"],
                     trace=trace,predictions_sha256=sha(dest))
        save(dest.with_suffix(".json"),audit)
        if i%10==0:
            print(key,policy,i,len(tasks),trace,flush=True)
    return len(tasks)


def run(args):
    ref = args.reference.resolve()
    proto = read(ref/"protocol.json")
    done = read(ref/"complete.json")
    rows = read(args.inputs)
    engine = sha(ROOT/"scripts/piers/full_model_semantic.py")
    if (len(rows)!=100 or done["sequences"]!=300 or done["protocol"]!=sha(ref/"protocol.json")
            or proto["ids"]!=[r["image_id"] for r in rows] or proto["engine"]!=engine
            or proto["hashes"]!=[r["input_sha256"] for r in rows] or len(set(proto["ids"]))!=100
            or proto["policies"]!=["reuse","medoid","outlier"] or not 0<=args.limit<=100
            or args.workers<1):
        raise ValueError("Round 6 cohort, engine or order mismatch")
    rows = rows[:args.limit] if args.limit else rows
    checkpoints = set()
    for r in rows:
        for name in proto["policies"]:
            a = read(ref/name/(r["image_id"]+".json"))
            if (a["input_sha256"]!=r["input_sha256"] or a["image_id"]!=r["image_id"]
                    or a["trace"]["tokens"][:16]!=TOKENS or a["ground_truth_reads"]
                    or a["weights_updated"] or a["memory_audit"]["fallbacks"]):
                raise ValueError("R6 baseline mismatch")
            checkpoints.add(a["checkpoint_sha256"])
    if len(checkpoints)!=1:
        raise ValueError("Unpaired checkpoints")
    checkpoint = checkpoints.pop()
    folder = args.out.resolve()
    folder.mkdir(parents=True,exist_ok=False)
    for policy in POLICIES:
        (folder/policy).mkdir()
    jobs = [(p,r) for r in rows for p in POLICIES]
    n = min(args.workers,len(jobs))
    save(folder/"protocol.json",dict(code=sha(Path(__file__)),engine=engine,inputs=sha(args.inputs),
        reference=done["protocol"],checkpoint=checkpoint,ids=[r["image_id"] for r in rows],
        hashes=[r["input_sha256"] for r in rows],workers=n,policies=POLICIES,tokens=TOKENS,
        tile=[8,4],weights="uniform or softmax of historical predictive entropy in nats, T=1",
        scope="Local controls inspired by EfficientTAM pooling and token representativeness. No paper reproduction.",
        rare_ids=[3,4,6,7],boundary="Valid unequal 4-neighbour GT endpoints, Chebyshev radius 2, horizontal wrap",
        primary=["mean-reuse","entropy-mean"],regions=["full","rare","boundary"]))
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=n) as pool:
        count = sum(pool.map(worker,[(jobs[i::n],folder,checkpoint) for i in range(n)]))
    if count!=len(jobs):
        raise ValueError("Incomplete evaluation")
    save(folder/"complete.json",dict(sequences=count,protocol=sha(folder/"protocol.json"),
                                      wall_s=time.monotonic()-start))
    print("DONE",count,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,default=REFERENCE)
    p.add_argument("--inputs",type=Path,default=INPUTS)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--limit",type=int,default=0)
    run(p.parse_args())
