"""One intermediate class-aware read budget on the same 80-route stress test."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import re
import numpy as np
from PIL import Image
from round8_matched import ROOT, SYN, SemanticEngine, ReadTrace, read, save, sha, iou

OUT = ROOT / "runs/round8/budget"
CAP = 4096


def worker(rows):
    engine = SemanticEngine(ROOT,"i2",0,dict(mode="class_aware",budget=CAP,keep_ratio=CAP/32768))
    r = engine.model.memory_bank.sparse_retriever
    original = r.retrieve
    cache = {}

    def retrieve(**kw):
        f,t = map(int,re.search(r"_f(\d+)_p(\d+)_",kw["memory_id"]).groups())
        key = (len(trace.lengths)>=8, f - (engine.model.memory_bank.num_maskmem-t))
        if key not in cache:
            feats, pos, idx, stats = original(**kw)
            if len(idx) != CAP//8:
                raise ValueError("Unexpected quota")
            cache[key] = idx, stats
            return feats, pos, idx, stats
        idx, stats = cache[key]
        return (kw["memory_tokens"].index_select(0,idx), kw["pos_tokens"].index_select(0,idx),
                idx, replace(stats,cache_hit=True,memory_id=kw["memory_id"]))

    r.retrieve = retrieve
    trace = ReadTrace(engine,"budget")
    results = []
    for row in rows:
        key = row["image"]
        source = SYN/"images"/(key+".png")
        if sha(source) != row["rgb"]:
            raise ValueError("Input mismatch")
        cache.clear()
        trace.reset()
        p,_,audit = engine.predict(source,project_on_device=True)
        stats = trace.summary(CAP,0)
        if (len(cache)!=16 or audit["forward_calls"]!=18 or audit["ground_truth_reads"]
                or audit["weights_updated"] or audit["memory_audit"]["fallbacks"]
                or audit["checkpoint_sha256"] != row["checkpoint"]):
            raise ValueError("Retrieval or checkpoint mismatch")
        file = OUT / (key+".png")
        Image.fromarray(p.argmax(0).astype(np.uint8)).save(file)
        results.append(dict(key=key,sha=sha(file),tokens=stats["tokens"],rgb=row["rgb"]))
    return results


def score():
    from round7_syn_score import scorer_index
    refs, mapping, _ = scorer_index(read(SYN/"protocol.json")["rows"])
    lut = np.full(256, 255, np.uint8)
    lut[:23] = mapping
    meta = {row["key"]:row for row in read(OUT/"frozen.json")["records"]}
    with np.load(OUT.parent/"matched/syn.npz") as f:
        ids, hist = f["ids"], f["hist"]
    if len(meta)!=80 or set(ids)!=meta.keys():
        raise ValueError("Unpaired images")
    mid = []
    for k in ids:
        pred = OUT/(k+".png")
        src = ROOT.parent/"data"/refs[k]["GT"]["path"]
        if sha(pred)!=meta[k]["sha"] or sha(src)!=refs[k]["GT_sha256"]:
            raise ValueError("Unpaired data")
        y = lut[np.asarray(Image.open(src))]
        p = np.asarray(Image.open(pred))[np.arange(1024)*400//1024]
        ok = y!=255
        mid.append(np.bincount(13*y[ok].astype(int)+p[ok],minlength=169))
    h = np.stack([hist[:,0], mid, hist[:,1]], axis=1)
    w = np.vstack([np.ones(80),np.random.default_rng(1234).multinomial(80,np.full(80,1/80),10000)])
    values = [iou(w @ h[:,i]) for i in range(3)]
    scores = dict(zip(("dense","4096","1024"),[float(v[0]) for v in values]))
    for i,name in [(0,"4096-dense"),(2,"4096-1024")]:
        d = values[1] - values[i]
        scores[name] = [float(d[0]),*np.quantile(d[1:],[.025,.975]).tolist()]
    np.savez_compressed(OUT/"paired.npz",ids=ids,hist=h)
    save(OUT/"metrics.json",scores)
    print(scores,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=["infer","score"])
    args = p.parse_args()
    if args.stage == "infer":
        OUT.mkdir(parents=True,exist_ok=False)
        rows = read(SYN/"decisions.json")["records"]
        with ProcessPoolExecutor(max_workers=8) as pool:
            results = sum(pool.map(worker,[rows[i::8] for i in range(8)]),[])
        save(OUT/"frozen.json",dict(cap=CAP,records=results,code=sha(__import__("pathlib").Path(__file__))))
    else:
        score()
