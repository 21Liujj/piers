"""Exact offline interventions on R37. Neither labels nor controls select a policy."""
import argparse
from math import comb, prod
from itertools import combinations, permutations
from round37_i1_sandwich import (ROOT, OUT as R37, BUNDLE, Path, np, read, write, check, same,
    digest, dictionary, inputs, schedule, replay, decode, _score, ticks)
from round26_i1_scores import CLASSES

OUT = ROOT / "results/round39/i1_value"
ARMS = ["semantic31", "centered32", "student_fixed", "r37_band"]
CONTROLS = ["student_fixed", "uniform", "permuted", "r37_band"]


def cover(m,b,d):
    """Exact probability of covering the d student errors with b out of m rows."""
    check(0 <= b <= m and 0 <= d <= m, "cardinalities")
    return 0. if b < d else comb(m-d,b-d) / comb(m,b)


def tests():
    for m in range(8):
        for b in range(m+1):
            samples = list(combinations(range(m),b))
            for d in range(m+1):
                np.testing.assert_allclose(cover(m,b,d),np.mean([set(range(d))<=set(s) for s in samples]))
    for m in range(1,7):
        bits = (np.arange(m*m).reshape(m,m) % 3 == 0)
        rows = [bits[np.arange(m),v] for v in permutations(range(m))]
        np.testing.assert_allclose(np.mean(rows,0), bits.mean(1))


def controls(x,area,model,fold,rec):
    # No ground truth. Recompute all scores only to form offline counterfactuals.
    valid = area >= 16
    shape = (6,*valid.shape)
    stu,teach,ask = [np.zeros(shape,bool) for _ in range(3)]
    perm = np.zeros(shape)
    donors = np.zeros(shape,int)
    for h,k,_,_,test in schedule(fold):
        t,q = rec[h,k,[1,4]]
        ids = np.flatnonzero(test)
        sub = x[ids]
        w = model["full"][h,k]
        s = ticks(_score(sub[:,:,:32].reshape(-1,32),model["student"][h,k])).reshape(-1,11)
        y = ticks(_score(sub.reshape(-1,41),w)).reshape(-1,11)
        stu[h,ids] = valid[ids] & (s > t)
        teach[h,ids] = valid[ids] & (y > t)
        ask[h,ids] = valid[ids] & (s-q <= t) & (t < s+q)
        perm[h,ids] = stu[h,ids]
        for c in range(11):
            ix = ids[ask[h,ids,c]]
            m = len(ix)
            if not m:
                continue
            base = np.repeat(x[ix,c,:32],m,axis=0)
            extra = np.tile(x[ix,c,32:],(m,1))
            pairs = ticks(_score(np.column_stack([base,extra]),w)).reshape(m,m) > t
            check(np.array_equal(np.diag(pairs),teach[h,ix,c]),"Identity permutation")
            perm[h,ix,c] = pairs.mean(1)
            donors[h,ix,c] = m
    band = np.where(ask,teach,stu)
    check((ask == (donors > 0)).all() and (band == teach).all(),"Reference R37 decisions")
    return stu,teach,ask,band,perm,donors


def study(data,h,st,tt,ask,band,perm,donors):
    valid = data["area"] >= 16
    n = valid.sum(1)
    b = ask.sum(1)
    flip = st != tt
    num = flip.sum(1)
    p = (b/np.maximum(n,1))[:,None]
    random = st*(1-p) + tt*p
    prob_match = prod(cover(int(m),int(k),int(d)) for m,k,d in zip(n,b,num))
    truth = data["truth"][:,:11]
    pos = truth > 0
    r = data["tp"][:,:11] / np.maximum(truth,1)
    check((r[~pos] == 0).all() and (num <= b).all(),"Recall support or budget")
    def stats(g):
        return [float(np.where(tt,1-g,g).sum()), float(g[~pos].sum()),
                float(100*(g*r).sum()/pos.sum())]
    rows = [stats(g.astype(float)) for g in (st,random,perm,band)]
    change = band.astype(int)-st
    same(np.array(rows[3])-rows[0],np.array([-int(num.sum()),change[~pos].sum(),
                                              100*(change*r).sum()/pos.sum()]))
    same(rows[1][0],float(((1-p)*flip).sum()))
    changes = [[str(data["ids"][i]),str(CLASSES[c]),int(change[i,c]),int(truth[i,c]),
                int(data["tp"][i,c]),int(donors[i,c]),float(perm[i,c])]
               for i,c in np.argwhere(flip)]
    return dict(split=h,requests=int(b.sum()),changes=changes,rows=rows,
                swappable=int((donors>1).sum()),variable=int(((perm>0)&(perm<1)).sum()),
                uniform_exact_teacher_probability=prob_match,
                images_n_b_d=[[int(m),int(k),int(d)] for m,k,d in zip(n,b,num) if k])


def compare_records(a,b):
    # Mixed-type change rows and variable-length lists of split dictionaries.
    if isinstance(a,dict):
        check(isinstance(b,dict) and a.keys()==b.keys(),"Record fields")
        for key in a:
            compare_records(a[key],b[key])
    elif isinstance(a,(list,tuple)):
        check(isinstance(b,list) and len(a)==len(b),"Record lengths")
        for left,right in zip(a,b):
            compare_records(left,right)
    else:
        same(a,b)


def run(verify):
    tests()
    data = inputs()
    x,_ = dictionary(data["x"])
    ref = read(R37/"metrics.json")
    check(ref["sources"][BUNDLE.parent.name]==digest(BUNDLE) and
          ref["code"]==digest(Path(__file__).with_name("round37_i1_sandwich.py")),"R37 sources")
    with np.load(BUNDLE,allow_pickle=False) as z:
        model = dict(z)
    arrays = controls(x,data["area"],model,data["fold"],np.asarray(ref["records"]))
    st,tt,ask,band,perm,donors = arrays
    old = decode(ref,"gates_hex")
    past = np.unpackbits(np.frombuffer(bytes.fromhex(ref["requests_hex"]),np.uint8))
    rq = past[:np.prod(ref["requests_shape"])].reshape(ref["requests_shape"])
    check(np.array_equal(old[:,7],band) and np.array_equal(old[:,2],tt)
          and np.array_equal(rq[:,0],ask),"R37 masks, calls and teacher")
    gates = np.stack([old[:,0],old[:,1],st,band],axis=1)
    out = replay(data,gates,ARMS,[(3,2),(2,1),(3,1)])
    same(np.array(out["rows"])[:,3],np.array(ref["rows"])[:,7])
    studies = [study(data,h,*group) for h,group in enumerate(zip(*arrays))]
    out.update(design=digest(OUT/"design.json"),code=digest(Path(__file__)),
               source=digest(R37/"metrics.json"),splits=ref["splits"],
               controls=CONTROLS,pre_fields=["teacher_disagreement","accepted_absent","positive_recall_percent"],
               change_fields=["id","class","gate_delta","actual_pixels","pre_tp","donors","permuted_accept_prob"],
               pre_exchange=studies)
    if verify:
        saved = read(OUT/"metrics.json")
        compare_records(out.pop("pre_exchange"),saved.pop("pre_exchange"))
        same(out,saved)
        print("PASS R39 row pairing, uniform routing, switching identity and matched replay")
    else:
        write(OUT/"metrics.json",out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["score","verify"])
    run(parser.parse_args().mode=="verify")
