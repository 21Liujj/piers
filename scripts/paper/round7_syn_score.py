"""Score frozen SynPASS predictions on native rows, pairing all comparisons by location."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from round6_vision_score import (CFG,ROOT,POLICIES,STARTS,SEED,Image,np,sha,read,verify,
                                 validate,summary,interval)
from round7_syn import SOURCE,select


def cohort(run,args):
    protocol,audits,checkpoint = validate(run)
    if protocol["dataset"]!="synpass13" or protocol["bootstrap_unit"]!="route":
        raise ValueError("Wrong evaluation protocol")
    verify(run/"inputs.json",protocol["inputs"])
    verify(run/"frozen.json",protocol["manifest"])
    frozen = read(run/"frozen.json")
    if frozen["worker"]!=protocol["code"] or frozen["script"]!=protocol["runner"]:
        raise ValueError("Inference code no longer matches the frozen manifest")
    verify(args.inputs,frozen["pool"])
    picked = select(read(args.inputs))
    rows = read(run/"inputs.json")
    n = len(rows)
    if (n!=(protocol["limit"] or 172) or n!=len(protocol["ids"]) or n>len(picked)
            or protocol["routes"]!=[r["route"] for r in rows]
            or protocol["weather"]!=[r["weather"] for r in rows]):
        raise ValueError("Unexpected group or weather metadata")
    for i,row in enumerate(rows):
        expected = dict(picked[i])
        expected["historical_input_sha256"] = expected.pop("input_sha256")
        if (any(row[k]!=v for k,v in expected.items()) or row["image_id"]!=protocol["ids"][i]
                or row["input_sha256"]!=protocol["hashes"][i]):
            raise ValueError("Invalid pairing or altered source frame")
    return rows,protocol,audits,checkpoint


def scorer_index(rows):
    index = CFG/"datasets/synpass_samples.json"
    samples = read(index)["samples"]
    by_key = {r["image_id"]:r for r in samples}
    if len(by_key)!=len(samples):
        raise ValueError("Ambiguous SynPASS index")
    for row in rows:
        ref = by_key[row["image_id"]]
        if (ref["source"]["path"]!=row["source"] or ref["source_sha256"]!=row["source_sha256"]
                or ref["canonical_pixel_sha256"]!=row["pixels"] or ref["GT"]["root"]!="data"
                or ref["original_size"]!=[2048,1024]):
            raise ValueError("The frozen source does not match the SynPASS label index")
    mapping = read(CFG/"tasks.json")["synpass13"]["map"]
    if len(mapping)!=23 or not set(mapping)<=set([*range(13),255]):
        raise ValueError("SynPASS13 taxonomy mismatch")
    return by_key,mapping,sha(index)


def collect_one(job):
    run,key,gtrow,mapping,plans,random_view = job
    path = ROOT.parent/"data"/gtrow["GT"]["path"]
    verify(path,gtrow["GT_sha256"])
    with Image.open(path) as image:
        raw = np.array(image)
    if raw.shape!=(1024,2048) or not np.isin(raw,[*range(23),255]).all():
        raise ValueError(f"Unexpected SynPASS native labels: {key}")
    lut = np.full(256,255,np.uint8)
    lut[:23] = mapping
    gt = lut[raw]
    # Round 4 scores native labels by projecting predictions back to 1024 rows.
    src = np.arange(1024)*400//1024
    cols = np.arange(2048)
    valid = gt!=255
    inner = (cols>=128)&(cols<1920)
    offset = gt.astype(np.int32)*13+169*inner.astype(np.int32)
    valid_offset = offset[valid]
    report = {}
    for policy in POLICIES:
        with np.load(run/policy/f"{key}.npz",allow_pickle=False) as z:
            if set(z.files)!={"base",*map(str,STARTS)}:
                raise ValueError("Missing fixed counterfactual")
            base = z["base"]
            if base.shape!=(400,2048) or base.dtype!=np.uint8 or base.max()>=13:
                raise ValueError("Invalid semantic map")
            b = base[src]
            h0 = np.bincount(valid_offset+b[valid],minlength=338)
            conf = {"base":h0}
            for x in STARTS:
                pred = z[str(x)]
                if pred.shape!=base.shape or pred.dtype!=np.uint8 or pred.max()>=13:
                    raise ValueError("Invalid fixed-view prediction")
                inside = (cols-x)%2048<512
                delta = pred!=base
                if delta[:,~inside].any():
                    raise ValueError(f"Pixels outside window changed: {key}/{x}")
                # Only changed native pixels contribute to the histogram increment.
                change = valid & delta[src]
                y,c = np.nonzero(change)
                h = offset[y,c]
                old,new = b[y,c],pred[src[y],c]
                increment = np.bincount(h+new,minlength=338)-np.bincount(h+old,minlength=338)
                conf[x] = h0+increment
                if conf[x].min()<0 or not np.array_equal(increment.reshape(2,13,13).sum(2),np.zeros((2,13))):
                    raise ValueError("Class mass changed")
        all_h = {"base":h0,**{f"fixed{x}":conf[x] for x in STARTS}}
        all_h.update({name:conf[x] for name,x in plans[policy].items()})
        all_h["uniform"] = np.mean([conf[x] for x in STARTS],axis=0)
        all_h["random"] = conf[random_view]
        for name,v in all_h.items():
            report[policy+"/"+name] = v.reshape(2,13,13)
    return report


def group_sum(h,inverse,count):
    out = np.zeros((count,*h.shape[1:]),dtype=h.dtype)
    np.add.at(out,inverse,h)
    return out


def diagnostic(ids,audits,inverse,weights):
    n = weights.shape[1]
    by_arm = {}
    decisions = {}
    for policy in POLICIES:
        data = [audits[policy,k] for k in ids]
        plans = [a["offline_probe"]["plans"] for a in data]
        decisions[policy] = {
            "selected":{k:dict(Counter(v[k] for v in plans)) for k in plans[0]},
            "joint_different":{k:sum(p[k]!=p["joint"] for p in plans) for k in plans[0]}}
        by_arm[policy] = dict(distortion=[a["distortion"] for a in data],
            duplicate_pct=[100*a["trace"]["duplicate_cells"]/9216 for a in data],
            mean_tv=[a["offline_probe"]["mean_tv"] for a in data])
    metrics = {}
    sizes = np.bincount(inverse,minlength=n)
    for metric in by_arm["reuse"]:
        values = {p:group_sum(np.asarray(by_arm[p][metric]),inverse,n)/sizes for p in POLICIES}
        out = dict(means={p:float(v.mean()) for p,v in values.items()})
        for a,b in (("medoid","reuse"),("outlier","reuse"),("medoid","outlier")):
            diff = values[a]-values[b]
            out[a+"-"+b] = dict(delta=float(diff.mean()),paired95=interval(weights@diff/n))
        metrics[metric] = out
    return dict(metrics=metrics,decisions=decisions)


def main(args):
    run = args.run.resolve()
    dest = args.out or run/"score"
    if dest.exists():
        raise FileExistsError(dest)
    if args.workers<1:
        raise ValueError("Require a positive scorer worker count")
    rows,protocol,audits,checkpoint = cohort(run,args)
    index,mapping,index_hash = scorer_index(rows)
    ids = protocol["ids"]
    groups,inverse = np.unique(protocol["routes"],return_inverse=True)
    n = len(groups)
    if len(ids)==172 and (n!=86 or (np.bincount(inverse)!=2).any()):
        raise ValueError("Wrong full-cohort location counts")
    selected = np.random.default_rng(SEED).choice(STARTS,size=len(ids))
    jobs = [(run,key,index[key],mapping,
            {p:audits[p,key]["offline_probe"]["plans"] for p in POLICIES},int(selected[i]))
            for i,key in enumerate(ids)]
    with ProcessPoolExecutor(max_workers=min(args.workers,len(jobs))) as pool:
        values = list(pool.map(collect_one,jobs))
    stacks = {k:np.stack([r[k] for r in values]) for k in values[0]}
    weights = np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),10000).astype(float)
    report = dict(dataset="synpass13",images=len(ids),groups=n,pilot=len(ids)!=172,
        weather=dict(Counter(protocol["weather"])),seed=SEED,bootstrap=len(weights),
        bootstrap_unit="route",seam_each_side=128,checkpoint=checkpoint,index=index_hash,
        taxonomy=mapping,code=sha(Path(__file__)),score_base=sha(Path(__file__).with_name("round6_vision_score.py")),
        protocol=sha(run/"protocol.json"),inference=protocol["code"],primary=protocol["primary"],
        uniform=protocol["uniform"],physical_forwards=23*len(ids)*3,single_view_forwards=19,
        base_forwards=18,native_shape=[1024,2048],loo_unit="route",
        uncertainty="Paired location bootstrap, pointwise percentile intervals, fixed 13-class macro denominator",
        mechanisms=diagnostic(ids,audits,inverse,weights))
    dest.mkdir(parents=True,exist_ok=False)
    for region in ("full","seam"):
        h = {k:v.sum(1) if region=="full" else v[:,0] for k,v in stacks.items()}
        grouped = {k:group_sum(v,inverse,n) for k,v in h.items()}
        report[region] = summary(grouped,weights)
        file = dest/f"{region}.npz"
        # Each policy/fixed<start> includes one 13x13 native confusion per image.
        np.savez_compressed(file,ids=ids,groups=protocol["routes"],weather=protocol["weather"],
                            starts=STARTS,random_starts=selected,**h)
        report[region]["histograms_sha256"] = sha(file)
        print(region,report[region]["memory"]["medoid-reuse:base"],
              report[region]["observation"]["medoid:joint-center"],
              report[region]["interaction"]["medoid-reuse:joint-center"],flush=True)
    with (dest/"metrics.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--inputs",type=Path,default=SOURCE)
    p.add_argument("--workers",type=int,default=6)
    main(p.parse_args())
