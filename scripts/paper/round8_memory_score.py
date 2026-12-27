"""Independent DensePASS scoring of the frozen R8 pooling and archived R6 base predictions."""
import argparse
from collections import defaultdict
from pathlib import Path
import json

from round6_vision_score import (ROOT,CFG,SEED,read,verify,sha,np,index_rows,load_gt,validate,
                                 iou,interval,POLICIES as OLD)

NEW = ("mean","entropy")
COST = [128*i for i in range(1,9)]*2
RARE = (3,4,6,7)


def audits(run,reference):
    done = read(run/"complete.json")
    verify(run/"protocol.json",done["protocol"])
    protocol = read(run/"protocol.json")
    verify(reference/"protocol.json",protocol["reference"])
    original,_,checkpoint = validate(reference)
    ids,hashes = protocol["ids"],protocol["hashes"]
    if (not 0<len(ids)<=100 or len(original["ids"])!=100 or ids!=original["ids"][:len(ids)]
            or hashes!=original["hashes"][:len(ids)] or protocol["checkpoint"]!=checkpoint
            or original["engine"]!=protocol["engine"] or done["sequences"]!=2*len(ids)
            or tuple(protocol["policies"])!=NEW or protocol["tokens"]!=COST
            or tuple(protocol["rare_ids"])!=RARE or protocol["tile"]!=[8,4]):
        raise ValueError("Protocol or pairing drift")
    sizes = defaultdict(list)
    for name in NEW:
        for key,digest in zip(ids,hashes):
            source = run/name
            a = read(source/f"{key}.json")
            verify(source/f"{key}.npz",a["predictions_sha256"])
            t,m = a["trace"],a["memory_audit"]
            size = t["mean_effective_tile_size"]
            if (a["image_id"]!=key or a["input_sha256"]!=digest or a["policy"]!=name
                    or a["checkpoint_sha256"]!=checkpoint or a["ground_truth_reads"]!=0
                    or a["weights_updated"] is not False or a["forward_calls"]!=18
                    or a["I3_budget"]!=0 or a["I3_selected_windows"] or m["fallbacks"] or m["calls"]!=72
                    or t["tokens"]!=COST or t["total"]!=9216 or t["peak"]!=1024 or t["reads"]!=72
                    or t["unique_blocks"]!=16 or t["verified_features_and_positions"] is not True
                    or not 1<=size<=32.0001 or (name=="mean" and abs(size-32)>.0001)):
                raise ValueError(f"Unverified budget or pooling: {key}/{name}")
            sizes[name].append(size)
    return protocol,sizes


def boundary(gt):
    """Band around endpoints of 4-connected class transitions, ignoring void edges."""
    valid = gt!=255
    right = valid & np.roll(valid,-1,axis=1) & (gt!=np.roll(gt,-1,axis=1))
    down = valid[:-1] & valid[1:] & (gt[:-1]!=gt[1:])
    edge = right|np.roll(right,1,axis=1)
    edge[:-1] |= down
    edge[1:] |= down
    horizontal = np.logical_or.reduce([np.roll(edge,j,axis=1) for j in range(-2,3)])
    padded = np.pad(horizontal,((2,2),(0,0)),mode="constant")
    band = np.logical_or.reduce([padded[j:j+len(gt)] for j in range(5)])
    return valid & band


def collect(args,protocol,labels,lut):
    hist = {k:defaultdict(list) for k in ("full","boundary")}
    for key in protocol["ids"]:
        gt = load_gt(labels[key],lut,args.gt_root)
        valid = gt!=255
        mask = boundary(gt)
        offset = gt[valid].astype(np.int32)*13+169*mask[valid].astype(np.int32)
        for name in (*OLD,*NEW):
            path = (args.run if name in NEW else args.reference)/name/f"{key}.npz"
            with np.load(path,allow_pickle=False) as z:
                a = z["base"]
            if a.shape!=gt.shape or a.dtype!=np.uint8 or a.max()>=13:
                raise ValueError(f"Bad semantic map: {key}/{name}")
            h = np.bincount(offset+a[valid],minlength=338).reshape(2,13,13)
            hist["full"][name].append(h.sum(0))
            hist["boundary"][name].append(h[1])
    archive = args.reference/"score/full.npz"
    if archive.is_file():
        with np.load(archive,allow_pickle=False) as z:
            n = len(protocol["ids"])
            if z["ids"][:n].tolist()!=protocol["ids"]:
                raise ValueError("R6 histogram order mismatch")
            for name in OLD:
                if not np.array_equal(z[name+"/base"][:n],np.stack(hist["full"][name])):
                    raise ValueError("R6 released base confusion differs")
    return hist,archive.is_file()


def statistics(hists,weights,classes):
    columns = np.asarray(classes)
    point,replicates,leave,records = {},{},{},{}
    for name,hs in hists.items():
        h = np.asarray(hs,dtype=float)
        total = h.sum(0)
        t = np.diagonal(h,axis1=1,axis2=2)[:,columns]
        u = (h.sum(1)+h.sum(2))[:,columns]-t
        bt,bu = weights@t,weights@u
        boot = np.divide(100*bt,bu,out=np.zeros_like(bt),where=bu>0)
        point[name] = iou(total)[columns]
        replicates[name] = boot.mean(1)
        leave[name] = iou(total-h)[:,columns].mean(1)
        records[name] = dict(miou=float(point[name].mean()),iou=point[name].tolist(),
                             sample95=interval(replicates[name]),valid_gt=total.sum(1)[columns].astype(int).tolist())
    comparisons = {}
    order = ("reuse","medoid","outlier","mean","entropy")
    for i,a in enumerate(order):
        for b in order[:i]:
            d = point[a]-point[b]
            jack = leave[a]-leave[b]
            comparisons[a+"-"+b] = dict(delta_pp=float(d.mean()),
                paired95=interval(replicates[a]-replicates[b]),per_class=d.tolist(),
                loo_range_pp=[float(jack.min()),float(jack.max())] if len(jack)>1 else None)
    return dict(classes=list(classes),arms=records,deltas=comparisons)


def main(args):
    dest = args.out or args.run/"score"
    if dest.exists():
        raise FileExistsError(dest)
    protocol,sizes = audits(args.run,args.reference)
    labels,lut,index_hash = index_rows(args,protocol)
    class_names = read(CFG/"tasks.json")["densepass13"]["classes"]
    if tuple(read(CFG/"memory.json")["rare_class_ids"])!=RARE:
        raise ValueError("Configured protected classes have changed")
    tables,compared = collect(args,protocol,labels,lut)
    n = len(protocol["ids"])
    w = np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),10000).astype(float)
    result = dict(images=n,pilot=n!=100,protocol=sha(args.run/"protocol.json"),code=sha(Path(__file__)),
        score_base=sha(Path(__file__).with_name("round6_vision_score.py")),index=index_hash,
        inference=protocol["code"],reference=protocol["reference"],r6_histograms_matched=compared,
        primary=protocol["primary"],scope=protocol["scope"],classes=class_names,
        checkpoint=protocol["checkpoint"],tokens=COST,reads=72,total_tokens=9216,
        peak_tokens=1024,base_forwards=18,extra_inference_forwards=n*2*18,
        weights=protocol["weights"],effective_tile_size={k:float(np.mean(v)) for k,v in sizes.items()},
        rare_definition="Full-image class IoUs averaged over the four configured protected IDs",
        boundary_definition=protocol["boundary"],bootstrap=len(w),seed=SEED,
        uncertainty="Paired image bootstrap. Pointwise percentile intervals. Zero union yields zero IoU.")
    for region,classes in (("full",range(13)),("rare",RARE),("boundary",range(13))):
        result[region] = statistics(tables["full" if region=="rare" else region],w,classes)
        s = result[region]
        print(region,{k:round(v["miou"],5) for k,v in s["arms"].items()},
              {k:(s["deltas"][k]["delta_pp"],s["deltas"][k]["paired95"]) for k in protocol["primary"]},
              flush=True)
    dest.mkdir(parents=True,exist_ok=False)
    for region,table in tables.items():
        file = dest/f"{region}.npz"
        np.savez_compressed(file,ids=protocol["ids"],**table)
        result[region]["histograms_sha256"] = sha(file)
    with (dest/"metrics.json").open("x") as f:
        json.dump(result,f,allow_nan=False,indent=2)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,default=ROOT/"runs/round6/vision")
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--index",type=Path)
    p.add_argument("--gt-root",type=Path)
    main(p.parse_args())
