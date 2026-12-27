"""A common alarm threshold valid for every budgeted gate between two endpoints."""
import argparse
from itertools import product
from round35_i1_lazy import (Path, ROOT, BUNDLE, DEFER, MERGE, dictionary, inputs, schedule, replay,
    check, read, write, same, digest, decode, np, SPLITS)
from round35_i1_gate import _score
from round13_i1 import calibrate

OUT=ROOT/"results/round36/i1_envelope"
ARMS=["semantic31","centered32","original_teacher","envelope_teacher",
      "cap0","cap1","cap2","band","envelope_upper"]
CAPS=(0,1,2,11)


def threshold(s,a,neg):
    """R13 grouped 20% cutoff, with exact count ties. Inputs are bounded in this experiment."""
    t,m,used,budget=calibrate(s,a,neg,20,True)
    check(np.max(abs(s))<1e20 and used<=max(0,budget),"R13 envelope")
    return t


def runtime(area,x,student,teacher,t,q,cap,fetch):
    """One panorama. No access to U or to the teacher outside the strict budget."""
    eligible=np.flatnonzero(area>=16)
    g=np.zeros(11,bool)
    if not len(eligible):
        return g,eligible
    s=_score(x[eligible],student)
    g[eligible]=s>t
    choices=np.flatnonzero((s-q<=t)&(t<s+q))
    order=np.argsort(abs(s[choices]-t),kind="stable")
    ask=eligible[choices[order[:cap]]]
    if len(ask):
        extra=fetch(ask)
        g[ask]=_score(np.column_stack((x[ask],extra)),teacher)>t
    return g,ask


def check_loo(s,a,neg):
    # For each held-out image i, all other images calibrate the envelope.
    # The pooled cutoff is a proof device and never enters prediction.
    valid=neg&(a>=16)
    candidates=np.sort(s[valid])[::-1]
    budget=int(neg.sum())//5
    oracle=candidates[budget] if budget<len(candidates) else -1e30
    alarms=0
    for i in range(len(s)):
        rest=np.arange(len(s))!=i
        t=threshold(s[rest],a[rest],neg[rest])
        check(t>=oracle,"Leave-one-out cutoff violates dominance")
        alarms+=int((valid[i]&(s[i]>t)).sum())
    check(5*alarms<=int(neg.sum()),"Exchangeable counting argument")
    return int(neg.sum()),alarms


def test_ties():
    for s,t,q,teacher in product(range(-2,3),range(-2,3),range(3),range(-3,4)):
        gate=teacher>t if s-q<=t<s+q else s>t
        check(gate==(min(s+q,max(s-q,teacher))>t),"Clipping identity")
    for count in (0,1,3,4,5,11):
        neg=np.broadcast_to(np.arange(11)<count,(6,11))
        check_loo(np.zeros((6,11)),np.full((6,11),16),neg)
    x=np.zeros((11,32))
    def never(idx):
        raise AssertionError("Unexpected additional features")
    g,ask=runtime(np.full(11,16),x,np.zeros((2,33)),None,0.,1.,0,never)
    check(not g.any() and not len(ask),"No available budget")


def main(verify):
    test_ties()
    d=inputs()
    x,_=dictionary(d["x"])
    with np.load(BUNDLE,allow_pickle=False) as src:
        model=dict(src)
    store=read(BUNDLE.parent/"metrics.json")
    check(digest(BUNDLE)==store["bundle"] and np.array_equal(d["fold"],model["fold"])
          and np.array_equal(model["splits"],SPLITS),"R35 source")
    old=read(DEFER/"metrics.json")
    previous=decode(old,"gates_hex")
    req=np.unpackbits(np.frombuffer(bytes.fromhex(old["stats"]["requests_hex"]),np.uint8))
    req=req[:6*2*100*11].reshape(6,2,100,11)[:,1]
    a=d["area"]
    negative=d["truth"][:,:11]==0
    gates=np.zeros((6,len(ARMS),100,11),bool)
    gates[:,:2]=d["votes"][:,:2]
    requests=np.zeros((6,4,100,11),bool)
    cuts=np.zeros((6,5,3))
    loo=np.zeros((6,100,2),int)
    over=np.zeros((6,100),bool)
    for h,k,train,cal,test in schedule(d["fold"]):
        student=model["student"][h,k]
        teacher=model["full"][h,k]
        q=model["radius"][h,k,0]
        original=model["threshold"][h,k,0]
        # Both endpoints are observable during calibration.
        s=_score(x[cal,:,:32].reshape(-1,32),student).reshape(-1,11)
        y=_score(x[cal].reshape(-1,41),teacher).reshape(-1,11)
        u=np.maximum(s,y)
        same(threshold(y,a[cal],negative[cal]),original)
        t=threshold(u,a[cal],negative[cal])
        check(t>=original,"Envelope less conservative than teacher")
        cuts[h,k]=[original,t,q]
        for i in np.flatnonzero(test):
            for j,cap in enumerate(CAPS):
                seen=[]
                def fetch(idx):
                    seen.extend(idx.tolist())
                    return x[i,idx,32:]
                g,ask=runtime(a[i],x[i,:,:32],student,teacher,t,q,cap,fetch)
                check(seen==ask.tolist() and len(seen)<=cap,"Budget")
                requests[h,j,i,ask]=True
                gates[h,j+4,i]=g
            # Diagnostic references opened only after all runtime calls for the image.
            eligible=a[i]>=16
            si=_score(x[i,:,:32],student)
            yi=_score(x[i],teacher)
            ui=np.maximum(si,yi)
            gates[h,2,i]=eligible&(yi>original)
            gates[h,3,i]=eligible&(yi>t)
            gates[h,8,i]=eligible&(ui>t)
            check(np.array_equal(gates[h,2,i],previous[h,2,i])
                  and np.array_equal(req[h,i],eligible&(abs(si-original)<=q)),"Teacher drift")
            check(np.array_equal(gates[h,7,i],eligible&(np.clip(yi,si-q,si+q)>t))
                  and np.all(~gates[h,3:8,i]|gates[h,8,i]),"Route dominance or clipping")
            over[h,i]=bool(np.any(eligible&(abs(si-yi)>q)))
            if not over[h,i]:
                check(np.array_equal(gates[h,7,i],gates[h,3,i]),"Residual guarantee")
            loo[h,i]=check_loo(np.vstack((u,ui)),np.vstack((a[cal],a[i])),
                               np.vstack((negative[cal],negative[i])))
    check(np.all(~requests[:,:-1]|requests[:,1:]),"Nested requests")
    report=replay(d,gates,ARMS,[(5,1),(5,2),(5,3),(5,4),(5,7),(7,2),(3,2)])
    same(np.array(report["rows"])[:,2],np.array(old["rows"])[:,2])
    diff=gates[:,4:8]!=gates[:,3:4]
    omitted=requests[:,3:4]&~requests
    check(np.all(~diff.any(3)|over[:,None]|omitted.any(3)),"Truncation bound")
    check(np.all(~diff[:,:-1]|diff[:,0:1]) and np.all(~diff[:,1:]|diff[:,:-1]),
          "Error cannot grow as more queries use the teacher")
    report.update(code=digest(Path(__file__)),design=digest(OUT/"design.json"),
        parent=digest(BUNDLE.parent/"metrics.json"),gate=digest(Path(__file__).with_name("round35_i1_gate.py")),
        splits=np.asarray(SPLITS).tolist(),caps=list(CAPS),cut_fields=["teacher","upper","radius"],
        cuts=cuts.tolist(),calls=requests.sum((2,3)).tolist(),images=requests.any(3).sum(2).tolist(),
        max_calls=requests.sum(3).max(2).tolist(),vs_same_teacher=diff.sum((2,3)).tolist(),
        vs_original=(gates[:,4:8]!=gates[:,2:3]).sum((2,3)).tolist(),
        residual_miss=over.sum(1).tolist(),omitted_images=omitted.any(3).sum(2).tolist(),
        loo_checks=600,max_loo_excess=int((5*loo[:,:,1]-loo[:,:,0]).max()))
    if verify:
        same(report,read(OUT/"metrics.json"))
    else:
        write(OUT/"metrics.json",report)
    print("PASS envelope, ties, 600 exchangeability checks, requests, caps and gate replay")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=["score","verify"])
    main(ap.parse_args().mode=="verify")
