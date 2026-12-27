"""Post hoc integer-signature stability. This does not model RGB corruptions."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
from round9_verify import arrays, np
from round10_ring_score import compare
from round11_active import ROOT, digest, read, require
from round11_active_score import PARTS
from round11_canon import choose, loss, W

OUT=ROOT/"results/round11/canon"
HALF=W//2


def kernels(cost):
    d=cost[:HALF]
    diff=np.stack([d-np.roll(d,i) for i in range(1,HALF)])
    sensitivity=diff.max(axis=1)
    require(np.all(sensitivity>0) and np.array_equal(sensitivity,-diff.min(axis=1)),
            "Single-column extremum requires this specific ring geometry")
    return sensitivity,diff.argmax(axis=1)


def bracket(r,col):
    n,d=int(r.numerator),int(r.denominator)
    return dict(min_l1=max(1,(n+d-1)//d),witness_l1=n//d+1,column=int(col))


def diagnose(s,cost,geometry,origins):
    require(choose(s,cost)[0]==origins,"Origin mismatch")
    j,p=origins
    den,places=geometry
    # Rotate the profile to put the selected weighted origin at 0.
    shifted=np.roll(s,-j)
    energy=np.correlate(np.r_[shifted,shifted[:-1]],cost,"valid")
    gaps=energy[1:HALF]-energy[0]
    require(gaps.min()>=0,"Wrong phase")
    best=min(range(HALF-1),key=lambda i:Fraction(int(gaps[i]),int(den[i])))
    phase=Fraction(int(gaps[best]),int(den[best]))
    alt=int((places[best]+j)%W)
    contrast=int(shifted[0]-shifted[HALF])
    require(contrast>=0,"Cyclic tie-breaking")
    opposite=(j+HALF)%W
    signed=bracket(phase,alt) if phase<=contrast else bracket(Fraction(contrast),opposite)
    other=s.copy()
    other[p]=-1
    q=int(other.argmax())
    peak=bracket(Fraction(int(s[p]-s[q])),q)
    out=dict(phase=bracket(phase,alt),weighted=signed,peak=peak)
    # A nonnegative single-column perturbation witnesses the upper endpoint.
    for key,b in out.items():
        v=s.copy()
        v[b["column"]]+=b["witness_l1"]
        if key=="peak":
            ok=v.max()>v[p]
        elif key=="weighted" and phase>contrast:
            ok=v[opposite]>v[j]
        else:
            e=np.correlate(np.r_[v,v[:-1]],cost,"valid")
            ok=e.min()<e[j]
        require(ok and 0<=b["witness_l1"]-b["min_l1"]<=1,"Invalid disruption certificate")
    return dict(total=int(s.sum()),first_contrast=contrast,phase_limits=bool(phase<=contrast),**out)


def summarize(rows):
    summary=dict(n=len(rows),phase_limits=sum(int(r["phase_limits"]) for r in rows))
    for k in ("phase","weighted","peak"):
        low=np.array([r[k]["min_l1"] for r in rows])
        high=np.array([r[k]["witness_l1"] for r in rows])
        mass=np.array([r["total"] for r in rows])
        summary[k]=dict(median_lower=float(np.median(low)),median_upper=float(np.median(high)),
            median_lower_ppm=float(np.median(low*1e6/mass)),
            median_upper_ppm=float(np.median(high*1e6/mass)),exact=int((low==high).sum()),
            single_unit_witness=int((high==1).sum()))
    return summary


def run(stage):
    proto=read(OUT/"protocol.json")
    frozen=read(OUT/"frozen.json")
    report=read(OUT/"metrics.json")
    require(frozen["protocol"]==digest(OUT/"protocol.json")
            and report["frozen"]==digest(OUT/"frozen.json"),"Source protocol")
    rec={r["key"]:r["origins"] for r in frozen["records"]}
    cost=loss(proto["plan"])
    geometry=kernels(cost)
    result=dict(code=digest(Path(__file__)),source=digest(OUT/"metrics.json"),
                scope="Post hoc deterministic L1 disruption of the integer edge profile. "
                "Signed perturbations for lower bound. Single positive injection for upper. "
                "Phase is modulo 1024. No pixel-space corruption or accuracy claim.")
    for part in PARTS:
        f=OUT/(part+"_paired.npz")
        require(digest(f)==report[part]["paired"],"Archive")
        z=arrays(f)
        ids=z["ids"].tolist()
        rows=[diagnose(s,cost,geometry,rec[k]) for k,s in zip(ids,z["signatures"])]
        require(len(ids)==len(rows)==report[part]["n"],"Incomplete cohort")
        result[part]=dict(summary=summarize(rows),by_id=dict(zip(ids,rows)))
        print(part,result[part]["summary"])
    if stage=="score":
        with (OUT/"margin.json").open("x") as f:
            json.dump(result,f,indent=2,allow_nan=False)
    else:
        require(compare(result,read(OUT/"margin.json")),"Changed stability certificate")
        print("PASS origin brackets and single-column witnesses")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["score","verify"])
    run(parser.parse_args().stage)
