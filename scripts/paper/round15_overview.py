"""Overall same-image comparisons. Never pool indoor and outdoor classes."""
import argparse
import numpy as np
from round15_yaw import ROOT, ARMS, SHIFTS, spec, read, save, digest, require
from round15_score import ci, bootstrap, compare

DATA = ROOT/"results"
BASE = DATA/"round15"


def miou(margins,w):
    a,y,p = margins.transpose(1,0,2)
    require(np.array_equal(y.sum(1),p.sum(1)) and np.all(a>=0) and np.all(a<=p)
            and np.all(a<=y), "Invalid confusion margins")
    return (100*(w@a)/(w@(y+p-a)).clip(1)).mean(1)


def margins(h):
    return np.stack([np.diagonal(h,axis1=1,axis2=2), h.sum(2), h.sum(1)],axis=1).astype(np.int64)


def outdoor():
    root = BASE/"i1_joint"
    report = read(root/"metrics.json")
    require(report["paired"]==digest(root/"paired.npz"), "I1 paired results")
    w = bootstrap(100)
    out = {}
    with np.load(DATA/"round12/joint/counts.npz",allow_pickle=False) as x, \
         np.load(root/"paired.npz",allow_pickle=False) as z:
        require(np.array_equal(x["ids"],z["ids"]) and len(set(x["ids"].tolist()))==100
                and x["routes"].tolist()==["fp18","ring10","index10"],
                "DensePASS order")
        for name, h in zip(x["routes"].tolist(), x["native"].reshape(3,100,13,13)):
            m = margins(h)
            raw = miou(m,w)
            book = z[name+"_margins"]
            require((book[:,:,:,1]==m[:,1]).all(), "Changed labels")
            for g,gate in enumerate(report["gates"]):
                score = {"raw":raw}
                for j,a in enumerate(report["arms"]):
                    v = miou(book[g,j],w)
                    require(abs(v[0]-report["profiles"][name][gate]["values"][a]["miou13"])<1e-8,
                            "I1 action mismatch")
                    score[a] = v
                out[name+"_"+gate] = score
    summary = {}
    for k,v in out.items():
        gate = k.split("_",1)[1]
        ref = out["fp18_"+gate]
        summary[k] = dict(level={a:ci(s) for a,s in v.items()},
                          gain_on_own_raw={a:ci(s-v["raw"]) for a,s in v.items()},
                          delta_same_action_vs_fp18={a:ci(s-ref[a]) for a,s in v.items()},
                          delta_vs_fp18_raw={a:ci(s-ref["raw"]) for a,s in v.items()})
    return summary


def yaw():
    folder = BASE/"yaw"
    p = read(folder/"protocol.json")
    locked = read(folder/"frozen.json")
    require(p==spec(DATA) and locked["protocol"]==digest(folder/"protocol.json"), "Yaw protocol")
    keys = [r["key"] for r in p["selected"]]
    refs = [read(DATA/"round14/original/frozen.json")["records"],
            [r["paired12"] for r in read(BASE/"ring/frozen.json")["records"]]]
    result = {"paired":digest(folder/"paired.npz")}
    with np.load(folder/"paired.npz",allow_pickle=False) as z, \
         np.load(DATA/"round14/original/paired.npz",allow_pickle=False) as old, \
         np.load(BASE/"ring/paired.npz",allow_pickle=False) as ring:
        require(z["ids"].tolist()==keys and z["arms"].tolist()==ARMS and z["shifts"].tolist()==SHIFTS,
                "ID or arm")
        idx = [old["ids"].tolist().index(k) for k in keys]
        require(all(np.array_equal(z[k],old[k][idx]) for k in ("groups","gt_sha"))
                and len(set(z["groups"].tolist()))==68,"Ground truth")
        h,c = z["hist"],z["changed"]
        require(h.shape==(68,2,3,8,8) and c.shape==(68,2,3) and h.min()>=0 and c.min()>=0
                and c.max()<=512*1024 and np.all(h.sum(-1)==h[:,:1,:1].sum(-1))
                and np.array_equal(h[:,0,0],old["hist"][idx])
                and np.array_equal(h[:,1,0],ring["hist"][idx,1]), "Yaw or unrolled class mismatch")
        result["valid"] = int(h[:,0,0].sum())
        w = bootstrap(68)
        scores = {}
        for j,a in enumerate(ARMS):
            rec = [r[a] for r in locked["records"]]
            require([r["key"] for r in rec]==keys and all(r["sha"][0]==refs[j][k]["sha"]
                    for r,k in zip(rec,idx)), "Yaw 0 raw digest")
            scores[a] = s = [miou(margins(h[:,j,i]),w) for i in range(3)]
            result[a] = {}
            for i,dx in enumerate(SHIFTS):
                require(np.array_equal(c[:,j,i]==0,[r["sha"][0]==r["sha"][i] for r in rec]),
                        "Yaw consistency")
                result[a][str(dx)] = dict(miou=ci(s[i]),delta_pp=ci(s[i]-s[0]),
                    changed=int(c[:,j,i].sum()),change_rate=ci(100*(w@c[:,j,i])/(68*512*1024)))
        result["delta_pp"] = {str(dx):ci(scores["paired12"][i]-scores["d18"][i])
                              for i,dx in enumerate(SHIFTS)}
        result["change_diff_pp"] = {str(dx):ci(100*(w@(c[:,1,i]-c[:,0,i]))/(68*512*1024))
                                     for i,dx in enumerate(SHIFTS)}
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["score","verify"])
    opt = parser.parse_args()
    obj = dict(outdoor=outdoor(),yaw=yaw())
    path = BASE/"overview.json"
    if opt.mode=="score":
        save(path,obj)
    else:
        require(compare(obj,read(path)), "Overview changed")
    print("PASS paired outdoor comparison and indoor yaw")
