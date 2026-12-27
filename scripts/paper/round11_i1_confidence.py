"""Replay the R3 semantic path and extract output confidence, without target labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from round11_i1_extract import ROOT, NAMES, check, read, digest, R9

R3 = ROOT/"runs/round3"
OUT = ROOT/"runs/round11/i1"
FIELDS = ["mean_max","mean_class","mean_entropy","mean_margin","sd_class",
          "p10_class","p50_class","p90_class","soft_iou"]


def statistics(raw,base):
    p = raw.astype(np.float32)
    den = p.sum(0)
    check(np.all(den>0) and np.isfinite(p).all() and p.min()>=0, "Invalid probability")
    p /= den
    pred = p.argmax(0)
    top = np.partition(p,-2,axis=0)[-2:]
    entropy = -(p*np.log(p.clip(1e-12))).sum(0)/np.log(13)
    x = np.zeros((11,len(FIELDS)))
    for c in range(11):
        mask = base==c
        if not mask.any():
            continue
        vals = p[c][mask].astype(float)
        other = np.where(pred[mask]==c,top[0][mask],top[1][mask])
        x[c] = [top[1][mask].mean(dtype=float),vals.mean(),entropy[mask].mean(dtype=float),
                (vals-other).mean(),vals.std(),*np.quantile(vals,[.1,.5,.9]),
                vals.sum()/(len(vals)+p[c].sum(dtype=float)-vals.sum())]
    return x,int(np.count_nonzero(pred!=base))


def worker(job):
    from round2_vision import CachedRead
    from study_inference import SemanticEngine
    profile,rows = job
    sparse = profile=="sparse"
    engine = SemanticEngine(ROOT,"i2" if sparse else "dense",2,
                            dict(mode="class_aware") if sparse else None)
    sampler = CachedRead(engine,"reuse") if sparse else None
    frozen = {r["key"]:r for r in read(R9/"frozen.json")["records"][profile]}
    summaries = []
    for j,row in enumerate(rows):
        k = row["image_id"]
        file = R3/profile/(k+".npz")
        manifest = read(file.with_suffix(".json"))
        plan = manifest["I3_selected_windows"]
        path = Path(row["path"])
        check(digest(path)==row["input_sha256"]==manifest["image_sha256"] and
              digest(file)==frozen[k]["source"]==manifest["output_sha256"] and
              manifest["checkpoint_sha256"]==engine.checkpoint_sha256 and
              len(plan) in [1,2] and not manifest["ground_truth_reads"], k)
        if sampler is not None:
            sampler.reset()
        def select(before,first,proposal):
            check(plan[0]==proposal[0],"R3 first view changed")
            return plan[1] if len(plan)==2 else None
        p,_,report=engine.predict(path,project_on_device=True,second_view=select)
        check(not report["weights_updated"] and not report["ground_truth_reads"] and
              report["I3_selected_windows"]==plan and not report["memory_audit"]["fallbacks"]
              and report["forward_calls"]==18+len(plan),k)
        with np.load(file,allow_pickle=False) as z:
            base=z["base"]
        r9file=R9/profile/(k+".npz")
        check(digest(r9file)==frozen[k]["sha"],k)
        with np.load(r9file,allow_pickle=False) as z:
            check(np.array_equal(np.packbits(np.arange(11)[:,None,None]==base,axis=2),
                                 z["projection_base"]), "R9 projection changed")
        x,count=statistics(p,base)
        summaries.append((profile,k,x,count,report["forward_calls"],digest(file.with_suffix(".json"))))
        if j%10==0:
            print(profile,k,j+1,len(rows),count,flush=True)
    return summaries


def run(n):
    check(n>=2 and n%2==0,"Use an even worker count")
    ids=read(R9/"protocol.json")["ids"]
    meta={r["image_id"]:r for r in read(ROOT/"runs/round5/dense/inputs.json")}
    rows=[meta[k] for k in ids]
    check(len(set(ids))==len(rows)==100,"Image cohort")
    tasks=[(p,rows[j::(n//2)]) for p in NAMES for j in range(n//2)]
    with ProcessPoolExecutor(max_workers=n,max_tasks_per_child=1) as pool:
        records=sum(pool.map(worker,tasks),[])
    d={(p,k):(x,q,c,s) for p,k,x,q,c,s in records}
    check(len(d)==len(records)==200,"Incomplete")
    x,changed,calls,hashes=[np.array([[d[p,k][j] for p in NAMES] for k in ids]) for j in range(4)]
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/"confidence.npz").open("xb") as f:
        np.savez_compressed(f,ids=ids,profiles=NAMES,x=x,changed_pixels=changed,calls=calls,
                            audits=hashes)
    manifest=dict(code=digest(Path(__file__)),fields=FIELDS,profiles=NAMES,workers=n,
                  confidence=digest(OUT/"confidence.npz"),source=digest(R9/"frozen.json"),
                  changed_pixels=changed.sum(0).tolist(),physical_calls=calls.sum(0).tolist(),
                  scope="R3 frozen views and R9 projection_base support. No labels.")
    with (OUT/"confidence.json").open("x",encoding="utf-8",newline="\n") as f:
        json.dump(manifest,f,indent=2)
    print("Confidence complete",manifest,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=4)
    run(p.parse_args().workers)
