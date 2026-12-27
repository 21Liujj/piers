"""Paired seam-minus-interior contrasts and class breakdowns, conditional on the chosen bands."""
import argparse
import numpy as np
from round16_seam import archive, check_seam, regions
from round16_score import OUT, ARMS, ROOMS, read, digest, save, jobs, verify, weights, interval, compare, require
from pathlib import Path


def scores(h,w):
    tp=h.diagonal(axis1=1,axis2=2)
    union=h.sum(1)+h.sum(2)-tp
    return 100*(w@tp)/(w@union).clip(1)


def region(full,edge,inside,part):
    sel=full["part"]==part
    draws=weights(int(sel.sum()))
    result={}
    deltas={}
    for k,x in (("full",full["hist"]), ("seam",edge["hist"]), ("interior",inside)):
        iou={name:scores(x[sel,i],draws) for i,name in enumerate(ARMS)}
        result[k]={}
        deltas[k]={}
        for a,b in (("d12","d18"),("s12","s18"),("s12","d18"),("s18","d18")):
            key=a+"-"+b
            v=iou[a]-iou[b]
            deltas[k][key]=v.mean(1)
            result[k][key]=dict(macro=interval(v.mean(1)),classes=[interval(col) for col in v.T])
    result["seam_minus_interior"]={k:interval(x-deltas["interior"][k]) for k,x in deltas["seam"].items()}
    return result


def run(mode):
    base=OUT/"visual"
    _,meta=jobs(base,Path("."))
    full,edge=archive(base/"paired.npz"),archive(base/"seam.npz")
    verify(full,meta)
    check_seam(edge,meta)
    inside=regions(full,edge)
    report=dict(whole=digest(base/"paired.npz"),edge=digest(base/"seam.npz"),
                labels=read(OUT.parents[1]/"configs/piers/paper20261109/tasks.json")["densepass13"]["classes"],
                parts={part:region(full,edge,inside,part) for part in ROOMS})
    path=OUT/"regions.json"
    if mode=="score":
        save(path,report)
    else:
        require(compare(report,read(path)),"Region drift")
    for name,r in report["parts"].items():
        print(name,r["seam_minus_interior"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["score","verify"])
    run(p.parse_args().mode)
