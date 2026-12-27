"""A selection-aware likelihood for R13 dual-head gating, CPU replay."""
import argparse
from round26_i1_scores import (ROOT, Path, inputs, schedule, decide, replay, read, write,
    digest, np, check, same, predict, SPLITS, SEED, DRAWS)
from round28_i1_rival import OUT as RIVAL, rivals
from round25_i1_consensus import decode
from round10_presence import fit, RIDGE

OUT=ROOT/"results/round29/i1_support"
ARMS=["semantic31","centered32","uniform","eligible_sem","eligible_centered","eligible_uniform"]


def support_score(x,keep,counts):
    # Keep is the conjunction of being in a training image and meeting the
    # inference-time minimum area. No other row enters either objective.
    xf = x[keep]
    t,_,miss = counts.transpose(0,2,1)[keep].T
    pos = t+miss>0
    mu,sd = xf.mean(0),xf.std(0).clip(.001)
    z = np.concatenate([np.ones((*x.shape[:2],1)),(x-mu)/sd],2)
    train = z[keep]
    check(len(train)>0 and pos.any() and (~pos).any() and RIDGE==4,"Empty block")
    b = fit(train,pos.astype(float))
    a = fit(train[pos],t[pos]/(t+miss)[pos])
    return z@b-np.logaddexp(0.,-(z@a)), [len(train),int(pos.sum()),int((~pos).sum())]


def main(verify):
    data = inputs()
    old = read(RIVAL/"metrics.json")
    previous = decode(old,"gates_hex")
    check(old["arms"][:2]==ARMS[:2] and old["splits"]==np.asarray(SPLITS).tolist(),"R28 control")
    area,counts,fold = (data[k] for k in ("area","counts","fold"))
    uniform = rivals(data["ids"],area)[0][-1]
    x = data["x"]["24_centered32"]
    designs = (x[:,:,:31],x,np.dstack((x,uniform)))
    neg = data["truth"][:,:11]==0
    gates = np.zeros((6,6,100,11),bool)
    cuts = np.zeros((6,6,5,4))
    sizes = np.zeros((6,5,3),np.int64)
    for h,k,train,cal,test in schedule(fold):
        keep = train[:,None] & (area>=16)
        for i,features in enumerate(designs):
            raw = predict(features,train,counts[train])[1]
            conditional,sizes[h,k] = support_score(features,keep,counts)
            if h==0:
                adversary,targets = features.copy(),counts.transpose(0,2,1).copy()
                adversary[~keep] = 1.e4
                targets[~keep] = [0,5000,0]
                alt,_ = support_score(adversary,keep,targets.transpose(0,2,1))
                same(alt[keep],conditional[keep])
            for j,v in ((i,raw),(i+3,conditional)):
                _,g,c = decide(v,area,neg,cal,test)
                gates[h,j,test] = g
                cuts[h,j,k] = c
            check(np.array_equal(gates[h,i,test],previous[h,old["arms"].index(ARMS[i]),test]),
                  "Unconditional fit changed")
    check(np.all(cuts[:,:,:,1]==cuts[:,0:1,:,1]) and np.all(cuts[:,:,:,2]<=cuts[:,:,:,3])
          and not (gates&(area<16)).any(),"Budget and eligibility")
    report = replay(data,gates,ARMS,[(5,1),(5,2),(5,3),(5,4),(4,1),(3,0),(5,0)])
    report.update(code=digest(Path(__file__)),design=digest(OUT/"design.json"),
        prior=digest(RIVAL/"metrics.json"),replay=digest(Path(__file__).with_name("round26_i1_scores.py")),
        folds=fold.tolist(),splits=np.asarray(SPLITS).tolist(),seed=SEED,draws=DRAWS,
        eligible=int((area>=16).sum()),positive=int(((area>=16)&~neg).sum()),
        training_sizes=sizes.tolist(),cuts=cuts.tolist())
    if verify:
        same(report,read(OUT/"metrics.json"))
    else:
        write(OUT/"metrics.json",report)
    print("PASS eligible-only dual fit, unchanged R28 controls, full calibration and paired metrics")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("score","verify"))
    main(ap.parse_args().stage=="verify")
