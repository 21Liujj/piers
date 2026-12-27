"""Descriptive Area5 strata from the two frozen transfer files. CPU, no fitting."""
from hashlib import sha256
import json
from pathlib import Path
import re
import numpy as np

ROOT=Path(__file__).resolve().parents[2]/"results/round13/transfer"
SELECT=["legacy18_macro","c4_index_raw","c4_index_macro","c4_index_balanced"]


def load():
    data=(ROOT/"paired.npz").read_bytes()
    proto=(ROOT/"protocol.json").read_bytes().replace(b"\r\n",b"\n")
    if (sha256(data).hexdigest()!="1ad2e5f5a6ec379e2600bf9bc5a596b23739b8b1023b2f3fef9399e6544ee8ca"
        or sha256(proto).hexdigest()!="9bec40b18e29cbafbd1b07d9258658adcf820c59bd2fdf7d81154e9f1c16b6fd"):
        raise ValueError("The published R13 transfer data have changed")
    p=json.loads(proto)
    rows=[r for r in p["rows"] if r["part"]=="heldout"]
    with np.load(ROOT/"paired.npz",allow_pickle=False) as z:
        ids,groups=z["ids"],z["groups"]
        h=z["hist"][:,[z["arms"].tolist().index(k) for k in SELECT]]
    if (ids.tolist()!=[r["key"] for r in rows] or groups.tolist()!=[r["group"] for r in rows]
            or len(set(ids))!=373 or len(set(groups))!=68 or h.shape!=(373,4,8,8)
            or h.min()<0 or not np.all(h.sum(-1)==h[:,:1].sum(-1))):
        raise ValueError("Unpaired labels or invalid identities")
    types=[]
    for k,g in zip(ids,groups):
        m=re.fullmatch(r"camera_[0-9a-f]+_([A-Za-z]+)_(\d+)_frame_equirectangular_domain_rgb",k)
        if not m or g!="area5_"+m[1]+"_"+m[2]:
            raise ValueError("Unknown room naming convention")
        types.append(m[1])
    # Reproduce the image selection in round13_indoor.cohort(2) without reading GT.
    seen=np.zeros(len(ids),bool)
    for g in sorted(set(groups)):
        def key(i):
            return sha256(("PIERS/R13/view/"+ids[i]).encode()).hexdigest()
        seen[sorted(np.flatnonzero(groups==g),key=key)[:2]]=True
    if seen.sum()!=134:
        raise ValueError("Unexpected historical sample")
    return h,groups,np.asarray(types),seen,p["classes"]


def scores(h):
    tp=np.diagonal(h,axis1=-2,axis2=-1)
    return 100*tp/(h.sum(-1)+h.sum(-2)-tp).clip(1)


def effects(h):
    legacy,raw,macro,balanced=scores(h).mean(-1)
    return np.array([macro-raw,macro-legacy,balanced-macro])


def diagnose(h,g,labels):
    total=h.sum(0)
    by_group=np.stack([h[g==k].sum(0) for k in sorted(set(g))])
    omitted=np.stack([effects(total-x) for x in by_group]) if len(by_group)>1 else None
    pos=(np.stack([effects(x) for x in by_group])>0).sum(0)
    miss=[labels[j] for j in np.flatnonzero(total[0].sum(1)==0)]
    print("  absent GT",miss,"positive groups",pos.tolist(),"leave-one-group-out",
          np.round([omitted.min(0),omitted.max(0)],3).tolist() if omitted is not None else "NA")
    for a,b in ((2,1),(3,2)):
        diff=total[a]-total[b]
        tp=diff.diagonal().copy()
        fp=diff.sum(0)-tp
        np.fill_diagonal(diff,0)
        i,j=np.unravel_index(diff.argmax(),diff.shape)
        print(" ",SELECT[a],"-",SELECT[b],"IoU pp",
              np.round(scores(total)[a]-scores(total)[b],3).tolist(),
              "delta TP",tp.tolist(),"delta FP",fp.tolist(),
              "largest error increase",labels[i],"->",labels[j],int(diff[i,j]))


def main():
    h,g,t,seen,labels=load()
    print("Class order",labels)
    strata=[(name,t==name) for name in sorted(set(t),key=lambda k:(-(t==k).sum(),k))]
    if not np.array_equal(sum(mask for _,mask in strata),np.ones(len(t),int)):
        raise ValueError("Room types are not exhaustive and disjoint")
    print("type images groups present_GT",*SELECT,"macro-raw macro-legacy_macro balanced-macro")
    for name,mask in strata+[("ALL",np.ones(len(t),bool)),("prior",seen),("other",~seen)]:
        x=h[mask].sum(0)
        print(name,mask.sum(),len(set(g[mask])),int((x[0].sum(1)>0).sum()),
              *(f"{s:.3f}" for s in scores(x).mean(-1)),*(f"{s:+.3f}" for s in effects(x)))
    for name,mask in strata:
        print(name)
        diagnose(h[mask],g[mask],labels)


if __name__=="__main__":
    main()
