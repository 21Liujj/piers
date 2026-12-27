"""R11 semantic posterior maps. Frozen R3 views. This pass cannot access labels.

python scripts/paper/round11_i1_pixel_infer.py --workers 6
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from round11_i1_extract import ROOT, NAMES, check, read, digest, R9

R3=ROOT/"runs/round3"
OUT=ROOT/"runs/round11/pixel"


def save(path,record):
    with path.open("x",encoding="utf8",newline="\n") as stream:
        json.dump(record,stream,indent=2,allow_nan=False)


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
        check(p.shape==(13,400,2048) and p.dtype==np.float16 and np.isfinite(p).all()
              and p.min()>=0 and np.all(p.sum(0,dtype=np.float32)>0),"Invalid posterior")
        # Save all source channels in the native dtype. No threshold or text input.
        out=OUT/profile/(k+".npy")
        with out.open("xb") as stream:
            np.save(stream,p,allow_pickle=False)
        count=int(np.count_nonzero(p.argmax(0)!=base))
        entry=dict(key=k,prediction=digest(out),calls=report["forward_calls"],changed=count,
                   source=digest(file.with_suffix(".json")),checkpoint=engine.checkpoint_sha256)
        save(out.with_suffix(".json"),entry)
        summaries.append((profile,entry))
        if j%5==0 or j+1==len(rows):
            print(profile,k,j+1,len(rows),count,flush=True)
    return summaries


def run(n):
    check(n>=2 and n%2==0,"Even worker count required")
    ids=read(R9/"protocol.json")["ids"]
    meta={r["image_id"]:r for r in read(ROOT/"runs/round5/dense/inputs.json")}
    check(len(set(ids))==len(ids)==100,"Image cohort")
    OUT.mkdir(exist_ok=True,parents=True)
    lock=OUT/"protocol.json"
    proto=dict(ids=ids,profiles=list(NAMES),source=digest(R9/"frozen.json"),
               code=digest(Path(__file__)),dtype="float16",shape=[13,400,2048],
               scope="Unmodified semantic probabilities, original R3 windows, no label reads.")
    if not lock.exists():
        save(lock,proto)
    check(read(lock)==proto and not (OUT/"frozen.json").exists(),"Output already frozen or code changed")
    tasks=[]
    records=[]
    for profile in NAMES:
        folder=OUT/profile
        folder.mkdir(exist_ok=True)
        rows=[]
        for k in ids:
            path=folder/(k+".npy")
            side=path.with_suffix(".json")
            if side.exists():
                entry=read(side)
                check(entry["key"]==k and entry["prediction"]==digest(path),"Damaged prior posterior")
                records.append((profile,entry))
            else:
                check(not path.exists(),"Incomplete map without audit")
                rows.append(meta[k])
        tasks.extend((profile,rows[j::(n//2)]) for j in range(min(len(rows),n//2)))
    if tasks:
        with ProcessPoolExecutor(max_workers=n,max_tasks_per_child=1) as pool:
            records+=sum(pool.map(worker,tasks),[])
    d={(p,r["key"]):r for p,r in records}
    check(len(d)==len(records)==200,"Incomplete posterior replay")
    master={p:[d[p,k] for k in ids] for p in NAMES}
    save(OUT/"frozen.json",dict(protocol=digest(lock),records=master,workers=n))
    for p in NAMES:
        print(p,"calls",sum(v["calls"] for v in master[p]),
              "changed",sum(v["changed"] for v in master[p]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=6)
    run(parser.parse_args().workers)
