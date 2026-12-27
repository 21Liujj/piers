"""Adjacent image ranks for a selective-query risk envelope. CPU replay only."""
import argparse
from round36_i1_envelope import (OUT as R36, ROOT, BUNDLE, DEFER, Path, np, read, write,
    check, same, digest, dictionary, inputs, schedule, replay, decode, SPLITS, _score, threshold)
from round26_i1_scores import SEED, DRAWS

OUT = ROOT/"results/round37/i1_sandwich"
ARMS = ["semantic31","centered32","teacher","r34_defer32","r36_band","r36_cap1",
        "r37_teacher","r37_band","r37_cap1_reject"]
TICKS = 10**7
RANK = 37
LIMIT = 10**15


def ticks(v):
    """The archived heads round to seven places. Subtractions use that integer lattice."""
    j = np.rint(np.asarray(v)*TICKS).astype(np.int64)
    check(np.all(abs(j)<LIMIT//8) and np.allclose(j/TICKS,v,rtol=0,atol=1.e-10), "Score scale")
    return j


def cut(score,area,neg):
    # R13 uses +/-1e30 sentinels. Substitute finite integer lattice sentinels out of range.
    value = threshold(score,area,neg)
    return int(max(-LIMIT,min(LIMIT,value)))


def residual(s,y,a):
    return np.where(a>=16,abs(s-y),0).max(1)


def radii(e):
    check(len(e)==40, "Calibration size")
    return np.sort(e)[RANK-2:RANK]


def dispatch(s,valid,t,q,cap,lookup):
    """One panorama. Every omitted in-band query is rejected, never served by the student."""
    direct = valid & (s-q>t)
    band = np.flatnonzero(valid & (s-q<=t) & (t<s+q))
    ask = band[np.argsort(abs(s[band]-t),kind="stable")[:cap]]
    if len(ask):
        direct[ask] = lookup(ask)>t
    return direct,ask


def audit(s,y,a,neg):
    """Hold one of the 41 panoramas out in turn, with both fitted heads fixed."""
    check(s.shape==y.shape==a.shape==neg.shape==(41,11), "Pooled shape")
    valid = a>=16
    absent = valid & neg
    e = residual(s,y,a)
    qstar = np.sort(e)[RANK-1]
    ustar = np.maximum(y,s-qstar)
    pool = np.sort(ustar[absent])[::-1]
    m = int(neg.sum())
    budget = m//5
    star = int(pool[budget]) if budget<len(pool) else -LIMIT
    pooled = absent & (ustar>star)
    totals = np.zeros(5,np.int64)
    for i in range(41):
        rest = np.arange(41)!=i
        lo,hi = radii(e[rest])
        check(lo<=qstar<=hi, "Order sandwich")
        ucal = np.maximum(y[rest],s[rest]-lo)
        utest = np.maximum(y[i],s[i]-hi)
        check((ucal>=ustar[rest]).all() and (utest<=ustar[i]).all(), "Score sandwich")
        t = cut(ucal,a[rest],neg[rest])
        check(t>=star, "Pooled threshold ordering")
        g,ask = dispatch(s[i],valid[i],t,hi,11,lambda ix:y[i,ix])
        one,limited = dispatch(s[i],valid[i],t,hi,1,lambda ix:y[i,ix])
        upper = valid[i] & (utest>t)
        check(np.array_equal(g,valid[i] & (np.clip(y[i],s[i]-hi,s[i]+hi)>t))
              and np.array_equal(limited,ask[:1]) and (~one | g).all()
              and (~g | upper).all() and (~(upper & neg[i]) | pooled[i]).all(), "Gate sandwich")
        if e[i]<=hi:
            check(np.array_equal(g,valid[i] & (y[i]>t)), "Band coverage")
        totals += [int(e[i]>hi),int((one&neg[i]).sum()),int((g&neg[i]).sum()),
                   int((upper&neg[i]).sum()),int(pooled[i].sum())]
    check(totals[0]<=4 and np.all(np.diff(totals[1:])>=0) and 5*totals[-1]<=m, "Pooled excess")
    return [m]+totals.tolist()


def tests():
    # Repeated ties, empty eligibility, negative budget, and equality on both band edges.
    a = np.full((41,11),16)
    x = np.arange(451,dtype=np.int64).reshape(41,11)%5
    for y,area,neg in ((x,a,x>=0),(-x,a,x>2),(x,a-1,x>1),(x,a,x<0)):
        audit(x,y,area,neg)
    check(cut(x[:40],a[:40],x[:40]<0)==LIMIT, "Infeasible CRC")
    s = np.array([-2,-1,0,1,2])
    g,asked = dispatch(s,s>=-2,0,1,1,lambda ids:np.ones(len(ids)))
    check(asked.tolist()==[2] and g.tolist()==[False,False,True,False,True], "Overflow rejection")
    g,asked = dispatch(s,s>=-2,0,1,11,lambda ids:np.ones(len(ids)))
    check(asked.tolist()==[2,3] and g.tolist()==[False,False,True,True,True], "Half-open band")


def run(verify):
    tests()
    d = inputs()
    x,_ = dictionary(d["x"])
    with np.load(BUNDLE,allow_pickle=False) as f:
        model = dict(f)
    ref,legacy = read(R36/"metrics.json"),read(DEFER/"metrics.json")
    check(read(OUT/"design.json")["arms"]==ARMS and read(BUNDLE.parent/"metrics.json")["bundle"]==digest(BUNDLE)
          and ref["parent"]==digest(BUNDLE.parent/"metrics.json")
          and ref["code"]==digest(Path(__file__).with_name("round36_i1_envelope.py"))
          and ref["gate"]==digest(Path(__file__).with_name("round35_i1_gate.py"))
          and np.array_equal(model["fold"],d["fold"]) and np.array_equal(model["splits"],SPLITS)
          and legacy["k"]==RANK,"Frozen references")
    a = d["area"]
    neg = d["truth"][:,:11]==0
    gates = np.zeros((6,len(ARMS),100,11),bool)
    old = decode(ref,"gates_hex")
    gates[:,:3] = old[:,:3]
    gates[:,3] = decode(legacy,"gates_hex")[:,legacy["names"].index("defer32")]
    gates[:,4:6] = old[:,[ref["names"].index(k) for k in ("band","cap1")]]
    requests = np.zeros((6,2,100,11),bool)
    records = np.zeros((6,5,7),np.int64)
    proof = np.zeros((6,100,6),np.int64)
    for h,k,tr,cal,test in schedule(d["fold"]):
        student,teacher = model["student"][h,k],model["full"][h,k]
        s = ticks(_score(x[cal,:,:32].reshape(-1,32),student)).reshape(-1,11)
        y = ticks(_score(x[cal].reshape(-1,41),teacher)).reshape(-1,11)
        area,n = a[cal],neg[cal]
        lo,hi = radii(residual(s,y,area))
        t0,t,tmax = [cut(v,area,n) for v in (y,np.maximum(y,s-lo),np.maximum(y,s))]
        check(t0<=t<=tmax, "Nested cutoffs")
        same(np.array([t0,tmax,hi])/TICKS,ref["cuts"][h][k])
        records[h,k] = [t0,t,tmax,lo,hi,int(n.sum()),int((n & (area>=16) & (s-lo>y)).sum())]
        for i in np.flatnonzero(test):
            valid = a[i]>=16
            si = ticks(_score(x[i,:,:32],student))
            for j,cap in enumerate((11,1)):
                visits = []
                def lookup(ix):
                    visits.extend(ix.tolist())
                    return ticks(_score(x[i,ix],teacher))
                g,ask = dispatch(si,valid,t,hi,cap,lookup)
                check(visits==ask.tolist() and len(set(visits))==len(ask)<=cap, "Request budget")
                requests[h,j,i,ask] = True
                gates[h,7+j,i] = g
            # The reference teacher and pooled proofs are evaluated after both runtime calls.
            yi = ticks(_score(x[i],teacher))
            gates[h,6,i] = valid & (yi>t)
            check(np.array_equal(gates[h,2,i],valid & (yi>t0))
                  and np.array_equal(gates[h,7,i],valid & (np.clip(yi,si-hi,si+hi)>t))
                  and (~gates[h,8,i] | gates[h,7,i]).all(),"Teacher or clipped gate")
            proof[h,i] = audit(np.vstack([s,si]),np.vstack([y,yi]),
                               np.vstack([area,a[i]]),np.vstack([n,neg[i]]))
    pairs = [(7,j) for j in (1,2,3,4,6)]+[(8,j) for j in (1,2,5,7)]
    report = replay(d,gates,ARMS,pairs)
    rows = np.array(report["rows"])
    same(rows[:,:3],np.array(ref["rows"])[:,:3])
    same(rows[:,3],np.array(legacy["rows"])[:,legacy["names"].index("defer32")])
    same(rows[:,4:6],np.array(ref["rows"])[:,[7,5]])
    check(not (requests[:,1] & ~requests[:,0]).any(), "Nested requests")
    compare = {}
    for i,j in pairs:
        before,after = gates[:,j],gates[:,i]
        compare[ARMS[i]+"-"+ARMS[j]] = dict(
            rejected=(before & ~after).sum((1,2)).tolist(),
            admitted=(after & ~before).sum((1,2)).tolist(),
            images=(before!=after).any(2).sum(1).tolist())
    costs = np.array(legacy["stats"]["requested"])[:,1:2]
    calls = np.column_stack([costs,np.asarray(ref["calls"])[:,[3,1]],requests.sum((2,3))])
    report.update(code=digest(Path(__file__)),design=digest(OUT/"design.json"),
        sources={p.parent.name:digest(p) for p in [DEFER/"metrics.json",BUNDLE,R36/"metrics.json"]},
        splits=np.asarray(SPLITS).tolist(),seed=SEED,draws=DRAWS,ticks=TICKS,
        fields=["teacher_ticks","sandwich_ticks","maximum_ticks","q36_ticks","q37_ticks",
                "absent","eligible_absent_upper_exceeds_teacher"],records=records.tolist(),
        calls_order=[ARMS[j] for j in [3,4,5,7,8]],calls=calls.tolist(),
        requested_images=requests.any(3).sum(2).tolist(),max_calls=requests.sum(3).max(2).tolist(),
        requests_shape=list(requests.shape),requests_hex=np.packbits(requests).tobytes().hex(),
        differences=compare,eligible=int((a>=16).sum()),proof_fields=["absent","uncovered_images",
        "cap1_accepts_absent","band_accepts_absent","upper_accepts_absent","pooled_accepts_absent"],
        proof=proof.tolist(),blocks=int(np.prod(proof.shape[:2])),
        max_excess=(5*proof[:,:,2:]-proof[:,:,:1]).max((0,1)).tolist())
    if verify:
        same(report,read(OUT/"metrics.json"))
    else:
        write(OUT/"metrics.json",report)
    print("PASS R37 adjacent ranks, 600 blocks x 41 exclusions, cutoffs, callbacks and paired replay")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["score","verify"])
    run(parser.parse_args().mode=="verify")
