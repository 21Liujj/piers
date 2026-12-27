"""Which persistent false alarms can fusion of existing hard gates resolve?"""
import argparse
from round24_i1_adaptive import (ROOT, read, write, check, digest, same, evidence, ACTIONS,
    CLASSES, C, SPLITS, SEED, DRAWS, evaluate, diffs, np, Path)

OUT = ROOT/"results/round25/i1_consensus"
DIR = {"24":"i1_adaptive","22":"i1_scale","21":"i1_control","18":"i1_clip"}
NAMES = ["semantic31","centered32","majority","intersection","union"]


def decode(d, field):
    shape = d["gates_shape"]
    return np.unpackbits(np.frombuffer(bytes.fromhex(d[field]),np.uint8))[:np.prod(shape)].reshape(shape).astype(bool)


def run(verify):
    plan = read(OUT/"design.json")
    selected, labels, refs, anchor = [], [], {}, None
    for k,folder in DIR.items():
        p = ROOT/("results/round"+k)/folder
        d = read(p/"metrics.json")
        refs[k] = digest(p/"metrics.json")
        check(d["splits"]==np.asarray(SPLITS).tolist() and d["classes"]==list(CLASSES[:C])
              and d["paired"]==digest(p/"paired.npz"),"Gate identity")
        g = decode(d,"gates_hex")
        if k=="24":
            anchor, baseline, base_alarm = d, g[:,1], decode(d,"alarms_hex")[:,1]
        check(np.array_equal(g[:,1],baseline),"Control drift")
        for name in plan["sources"][k]:
            selected.append(g[:,d["arms"].index(name)])
            labels.append(k+"_"+name)
    votes = np.stack(selected,1)
    check(votes.shape==(6,15,100,11) and labels[:2]==["24_semantic31","24_centered32"],"Vote axes")
    count = votes.sum(1)
    decisions = np.stack((votes[:,0],baseline,count>=8,count==15,count>0),1)
    ids, owner, src, dst, mass, cells, _, choices, book, _, _ = evidence()
    tp, truth, pixels = book[:,ACTIONS.index("unchanged")].astype(np.int64).transpose(1,0,2)
    valid = truth[:,:C]>0
    use = choices["macro"]
    win = cells[np.arange(len(owner)),dst][use]
    loss = cells[np.arange(len(owner)),src][use]
    owner,src,dst,mass = (q[use] for q in (owner,src,dst,mass))
    def add(c,q):
        return np.bincount(owner*C+c,weights=q,minlength=100*C).reshape(100,C).astype(np.int64)
    floor = pixels[:,:C]-add(src,mass)
    protected = (floor>=16)&(count==15)&(~valid)
    bound = protected.all(0)
    old = base_alarm.all(0)
    prior = read(ROOT/"results/round16/i1_audit/metrics.json")
    check({(r["key"],r["query"]) for r in prior["persistent"]}==
          {(ids[i],CLASSES[j]) for i,j in np.argwhere(old)} and old.sum()==13 and valid.sum()==869,
          "Persistent error identity")
    w = np.vstack([np.ones(100),np.random.default_rng(SEED).multinomial(100,np.full(100,.01),DRAWS)])
    fields = ["alarms","positive_recall","mask11","miou13","fp","tp"]
    def assess(g,weights):
        active = g[owner,src]&g[owner,dst]
        a,p = tp.copy(),pixels.copy()
        a[:,:C] += add(dst,active*win)-add(src,active*loss)
        p[:,:C] += add(dst,active*mass)-add(src,active*mass)
        check(np.all(p[:,:C]>=floor) and np.all(a>=0) and np.all(a<=p) and np.all(a<=truth),"Exchange")
        vals,alarms = evaluate(a,truth,p,g,weights)
        return [int(alarms.sum())]+[float(vals[k][0]) for k in fields[1:]],vals,alarms
    rows,keep = [],[]
    for h,gates in enumerate(decisions):
        results = [assess(g,w if h==0 else w[:1]) for g in gates]
        row = [r[0] for r in results]
        a = np.stack([r[2] for r in results])
        for j in range(2):
            same(row[j],[anchor["rows"][h][j][anchor["columns"].index(k)] for k in fields])
        check(np.array_equal(a[1],base_alarm[h]) and np.all(~protected[h]|a),"Bound or control")
        rows.append(row)
        keep.append(a)
        if h==0:
            comparisons = {NAMES[j]:diffs(results[j][1],results[1][1]) for j in (0,2,3,4)}
    arr = np.array(rows)
    keep = np.stack(keep)
    passed = (arr[:,:,0]<arr[:,1:2,0])&(arr[:,:,1]>=arr[:,1:2,1])
    per_case = [dict(key=ids[i],query=CLASSES[c],votes=count[:,i,c].tolist(),
                     before=int(pixels[i,c]),lower_bound=int(floor[i,c]),locked=bool(bound[i,c]),
                     rejectors=[labels[j] for j in range(15) if not votes[:,j,i,c].all()])
                for i,c in np.argwhere(old)]
    report = dict(design=digest(OUT/"design.json"),code=digest(Path(__file__)),refs=refs,
                  models=labels,arms=NAMES,columns=fields,splits=anchor["splits"],seed=SEED,draws=DRAWS,
                  rows=rows,mean=arr.mean(0).tolist(),passes=passed.sum(0).tolist(),
                  contrasts=comparisons,old13=per_case,certified=int((bound&old).sum()),
                  old13_still_alarm=(keep.all(0)&old).sum((1,2)).tolist(),
                  positive_unanimous=int((valid&(count==15).all(0)).sum()),
                  positive_never=int((valid&(count==0).all(0)).sum()))
    if verify:
        saved = read(OUT/"metrics.json")
        check(report.pop("old13")==saved.pop("old13"),"Case-level vote or bound changed")
        same(report,saved)
    else:
        write(OUT/"metrics.json",report)
    print("PASS",report["certified"],report["passes"])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=["score","verify"])
    run(ap.parse_args().mode=="verify")
