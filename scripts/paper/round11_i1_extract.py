"""Extract image-only semantic shapes and independent text-mask overlap, no labels.

Run once on the machine holding the R9 and study-cache snapshots. The small
feature table contains no raw RGB, pixel labels or masks.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R9 = ROOT / "runs/round9/i1"
CACHE = ROOT / "runs/study-cache"
NAMES = ("sparse", "dense")
LUT = np.array([i.bit_count() for i in range(256)],np.uint8)
SEM = ["area","nonempty_rows","height_mean","height_sd","grid_peak","grid_log_count",
       "grid_entropy","grid_concentration","meridian_concentration","log_boundary",
       "boundary_fraction","vertical_extent"] + ["class_"+str(i) for i in range(11)]
MARGINAL = ["log_text_area","has_text","log_area_ratio","text_height","text_height_sd"]
MATCH = ["log_intersection","has_overlap","semantic_coverage","text_coverage",
         "dice","cosine","soft_grid_overlap","relative_horizontal_phase"]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def moments(mask):
    counts = LUT[mask]
    row = counts.sum(2)
    area = row.sum(1)
    den = area.clip(1)
    y = (np.arange(400)+.5)/400
    height = row @ y / den
    sd = np.sqrt((row @ (y*y) / den-height*height).clip(0))
    grid = counts.reshape(11,8,50,32,8).sum((2,4))/den[:,None,None]
    phi = (np.arange(256)+.5)*(2*np.pi/256)
    phase = counts.sum(1) @ np.stack((np.cos(phi),np.sin(phi)),1)/den[:,None]
    return area,row,height,sd,grid,phase


def features(s,t):
    check(t.shape==s.shape==(11,400,256) and s.dtype==t.dtype==np.uint8,"R9 mask geometry")
    a,row,h,d,g,v = moments(s)
    b,_,ht,dt,gt,vt = moments(t)
    # Horizontal perimeter wraps. Use bit shifts to avoid unpacking all masks.
    left = (s>>1) | (np.roll(s,1,axis=2)<<7)
    border = LUT[left^s].sum((1,2))+LUT[s[:,1:]^s[:,:-1]].sum((1,2))
    used = row>0
    extent = np.where(a>0,400-used.argmax(1)-used[:,::-1].argmax(1),0)
    shape = np.column_stack([np.log1p(a),np.log1p(used.sum(1)),h,d,g.max((1,2)),
        np.log1p((g>0).sum((1,2))),-(g*np.log(g.clip(1.e-10))).sum((1,2)),
        (g*g).sum((1,2)),np.linalg.norm(v,axis=1),np.log1p(border),border/a.clip(1),
        extent/400,np.eye(11)])
    marginal = np.column_stack([np.log1p(b),b>0,np.abs(np.log1p(b)-np.log1p(a)),ht,dt])
    def agree(half):
        other = np.roll(t,128,2) if half else t
        c = LUT[s&other].sum((1,2)).astype(float)
        blocks = np.roll(gt,16,2) if half else gt
        phase = -vt if half else vt
        return np.column_stack([np.log1p(c),c>0,c/a.clip(1),c/b.clip(1),
            2*c/(a+b).clip(1),c/np.sqrt((a*b).clip(1)),np.minimum(g,blocks).sum((1,2)),
            (phase*v).sum(1)])
    x = np.column_stack([shape,marginal,agree(False),agree(True)])
    check(x.shape==(11,len(SEM)+len(MARGINAL)+2*len(MATCH)) and np.isfinite(x).all(),
          "Nonfinite features")
    return a,x


def extract(out):
    out.mkdir(parents=True,exist_ok=False)
    frozen = read(R9/"frozen.json")
    ids = read(R9/"protocol.json")["ids"]
    check(digest(R9/"protocol.json")==frozen["protocol"] and len(set(ids))==len(ids)==100,
          "R9 manifest mismatch")
    rows = {p:{r["key"]:r for r in frozen["records"][p]} for p in NAMES}
    audits, x, area = [],[],[]
    for i,key in enumerate(ids):
        raw_hash = {}
        masks=[]
        for variant in ("dense","i2"):
            file = CACHE/"evidence"/variant/(key+".npz")
            with np.load(file,allow_pickle=False) as f:
                masks.append(f["independent"])
            raw_hash[variant]=digest(file)
        check(np.array_equal(*masks),"Text differs across raw sources: "+key)
        raw_hash["independent"]=sha256(masks[0].tobytes()).hexdigest()
        pair,areas=[],[]
        for p in NAMES:
            path=R9/p/(key+".npz")
            check(digest(path)==rows[p][key]["sha"],"R9 digest "+key)
            with np.load(path,allow_pickle=False) as z:
                a,feat=features(z["projection_base"],masks[0])
            pair.append(feat)
            areas.append(a)
        x.append(pair)
        area.append(areas)
        audits.append(raw_hash)
        if i%20==0:
            print("Extracted",i+1,key,flush=True)
    dest=out/"features.npz"
    with dest.open("xb") as stream:
        np.savez_compressed(stream,ids=ids,profiles=NAMES,x=x,area=area)
    manifest=dict(ids=ids,profiles=NAMES,semantic=SEM,marginal=MARGINAL,match=MATCH,
        counterfactual="Only the text mask rotates by 1024 columns, keeping both marginals.",
        semantic_source="projection_base",text_source="study-cache/evidence/{dense,i2}/independent",
        source=digest(R9/"frozen.json"),features=digest(dest),code=digest(Path(__file__)),
        evidence=audits)
    with (out/"features.json").open("x",encoding="utf8",newline="\n") as f:
        json.dump(manifest,f,allow_nan=False,indent=2)
    print("Extracted",len(ids),"matched panoramas, 2 memory profiles")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=ROOT/"runs/round11/i1")
    extract(parser.parse_args().out)
