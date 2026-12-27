"""Post hoc crossing of frozen decision policies and spatial query gates."""
import argparse
from round13_i1_pair import experiment
from round13_i1_vote import (OUT, Path, digest, read, write, check, same, CAPS, NAMES,
                              evaluate, COLUMNS, np, ci)


def run(verify):
    pair,actions,owner,src,dest,margins,w=experiment(return_policy=True)
    prior=read(OUT/"metrics.json")
    path=OUT/"index10.npz"
    check(prior["profiles"]["index10"]["arrays"]==digest(path),"Spatial gate provenance")
    votes=read(OUT/"vote.json")
    check(votes["prior"]==digest(OUT/"metrics.json"),"Vote provenance")
    ref=votes["profiles"]["index10"]["values"]
    with np.load(path,allow_pickle=False) as z:
        gate=z["gates"][CAPS.index(20)]
    policies={m+"_four":gate[:,NAMES.index(m)].sum(0)>=4
              for m in ("dual40","confidence","rotated","aligned","centered")}
    policies["dual40_single"]=gate[0,NAMES.index("dual40")]
    report=dict(code=digest(Path(__file__)),pair_code=digest(Path(__file__).with_name("round13_i1_pair.py")),
                vote=digest(OUT/"vote.json"),reference=pair,results={},delta={})
    tracks={}
    for key,allow in policies.items():
        active=allow[owner,src]&allow[owner,dest]
        expected=None
        for policy,a in actions.items():
            tag=key+"_"+policy
            tp,y,n=margins(active&a).transpose(1,0,2)
            v,alarms=evaluate(tp,y,n,allow,w)
            if expected is None:
                expected=alarms
            check(np.array_equal(expected,alarms),"Local actions changed alarms")
            if policy=="macro" and key in ref:
                same({k:ci(v[k]) for k in COLUMNS},ref[key]["metrics"])
                check(alarms.sum()==ref[key]["alarms"],"Alarm count mismatch")
            v["wall"]=100*(w@tp[:,3])/(w@(n[:,3]+y[:,3]-tp[:,3])).clip(1)
            tracks[tag]=v
            report["results"][tag]=dict(alarms=int(alarms.sum()),metrics={k:ci(x) for k,x in v.items()})
    for g in policies:
        for refname in ("direct","macro","semantic"):
            a,b=g+"_pair",g+"_"+refname
            report["delta"][a+"-"+b]={k:ci(x-tracks[b][k]) for k,x in tracks[a].items()}
    for g in ("confidence_four","dual40_four","rotated_four","dual40_single"):
        a,b="centered_four_pair",g+"_pair"
        report["delta"][a+"-"+b]={k:ci(x-tracks[b][k]) for k,x in tracks[a].items()}
    for k,v in report["results"].items():
        if k.endswith("pair"):
            print(k,v["alarms"],[round(v["metrics"][x][0],4) for x in COLUMNS[:4]])
    if verify:
        archived=read(OUT/"combined.json")
        check(report["reference"]["selection"].pop("pairs")==
              archived["reference"]["selection"].pop("pairs"),"Fold-specific pair lists")
        same(report,archived)
        print("PASS 24 complete pipelines and paired bootstrap comparisons")
    else:
        write(OUT/"combined.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["score","verify"])
    run(p.parse_args().stage=="verify")
