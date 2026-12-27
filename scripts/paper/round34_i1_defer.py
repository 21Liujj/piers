"""Distill a log-score correction and defer only within an image-calibrated band."""
import argparse
from round26_i1_scores import (inputs, schedule, decide, replay, OUT as TEACHER, ROOT, np,
    Path, read, write, digest, check, same, SPLITS, SEED, DRAWS, predict, C)
from round25_i1_consensus import decode

OUT=ROOT/"results/round34/i1_defer"
ARMS=["semantic31","centered32","teacher","student31","student32","defer31","defer32"]
K=37


def project(x,train,base,coef,teacher_train):
    # No feature outside x enters the folded prediction. The correction is fit
    # only on the training images using the teacher's in-sample log scores.
    p=x.shape[2]
    mu,sd,b,c=np.split(coef,[p,2*p,3*p+1])
    z=(x-mu)/sd
    z=np.concatenate((np.ones((*z.shape[:2],1)),z),axis=2)
    A=z[train].reshape(-1,p+1)
    r=(teacher_train-base[train]).ravel()
    penalty=np.diag([0.]+[4.]*p)
    delta=np.linalg.solve(A.T@A+penalty,A.T@r)
    check(np.max(np.abs(A.T@(A@delta-r)+penalty@delta))<1e-7,"Projection")
    folded=np.r_[mu,sd,b+delta,c]
    student=infer(x,folded)
    same(student,base+z@delta)
    return student,folded


def infer(x,coef):
    """Standalone student inference from raw descriptors and two folded heads."""
    p=x.shape[2]
    mu,sd,b,c=np.split(coef,[p,2*p,3*p+1])
    z=(x-mu)/sd
    return b[0]+z@b[1:]-np.logaddexp(0.,-c[0]-z@c[1:])


def route(score,eligible,cut,q,lookup):
    """No labels, non-routed teacher predictions or test-wide statistics."""
    ask=eligible & (np.abs(score-cut)<=q)
    gate=eligible & (score>cut)
    if ask.any():
        gate[ask]=lookup(np.nonzero(ask))>cut
    return gate,ask


def bands(data):
    neg=data["truth"][:,:C]==0
    area,counts=data["area"],data["counts"]
    eligible=area>=16
    gates=np.zeros((6,len(ARMS),100,C),bool)
    asks=np.zeros((6,2,100,C),bool)
    residual=np.zeros((6,2,100))
    covered=np.zeros_like(residual,dtype=bool)
    radii=np.zeros((6,2,5))
    cuts=np.zeros((6,5,5,4))
    weights={}
    for h,k,tr,cal,te in schedule(data["fold"]):
        raw=[]; coefficients=[]
        for x in data["x"].values():
            _,v,_,coef=predict(x,tr,counts[tr])
            raw.append(v)
            coefficients.append(coef)
        teacher=np.mean(np.stack(raw),axis=0)
        for j,v in enumerate((raw[0],raw[1],teacher)):
            _,g,c=decide(v,area,neg,cal,te)
            gates[h,j,te]=g
            cuts[h,j,k]=c
        cutoff=cuts[h,2,k,0]
        for j,name in enumerate(("24_semantic31","24_centered32")):
            x=data["x"][name]
            s,coef=project(x,tr,raw[j],coefficients[j],teacher[tr])
            if h==0:
                weights[f"test{k}_{x.shape[-1]}"]=coef.tolist()
            _,g,c=decide(s,area,neg,cal,te)
            gates[h,3+j,te]=g
            cuts[h,3+j,k]=c
            sv,tv=s.round(7),teacher.round(7)
            ec=np.where(eligible[cal],np.abs(sv[cal]-tv[cal]),0.).max(1)
            q=float(np.sort(ec)[K-1])
            radii[h,j,k]=q
            called=np.zeros_like(eligible[te])
            def lookup(idx):
                called[idx]=True
                return tv[np.flatnonzero(te)[idx[0]],idx[1]]
            gate,ask=route(sv[te],eligible[te],cutoff,q,lookup)
            check(np.array_equal(called,ask),"Unnecessary teacher lookup")
            gates[h,5+j,te]=gate
            asks[h,j,te]=ask
            # Only the evaluator looks at counterfactual predictions on skipped queries.
            err=np.where(eligible[te],np.abs(sv[te]-tv[te]),0.)
            residual[h,j,te]=err.max(1)
            covered[h,j,te]=err.max(1)<=q
            mismatch=gate!=gates[h,2,te]
            check(not (mismatch & ((err<=q)|ask|~eligible[te])).any(),"Band implication")
    prior=read(TEACHER/"metrics.json")
    same(gates[:,:2],data["votes"][:,:2])
    same(gates[:,2],decode(prior,"gates_hex")[:,prior["names"].index("mean")])
    same(cuts[:,2],np.asarray(prior["cuts"])[:,2])
    check(not (asks & ~eligible).any(),"Ineligible referral")
    diff=gates[:,5:]!=gates[:,2:3]
    stats=dict(eligible=int(eligible.sum()),images=100,
        requested=asks.sum((2,3)).tolist(),no_request_images=(~asks.any(3)).sum(2).tolist(),
        residual_above_radius=(~covered).sum(2).tolist(),query_disagreements=diff.sum((2,3)).tolist(),
        image_disagreements=diff.any(3).sum(2).tolist(),q=radii.tolist(),
        max_error=residual.max(2).tolist(),requests_shape=list(asks.shape),
        requests_hex=np.packbits(asks).tobytes().hex(),band_order=["defer31","defer32"])
    return gates,stats,cuts,weights


def main(verify):
    # Unit tests for equality, an empty request and ineligible proposals.
    sv=np.array([[.5,.2,.8,.51]])
    ok=np.array([[True,True,True,False]])
    g,a=route(sv,ok,.5,0.,lambda idx:np.array([.6]))
    check(g.tolist()==[[True,False,True,False]] and a.tolist()==[[True,False,False,False]],"Ties")
    route(sv,~np.ones_like(ok),.5,1.,lambda idx:1/0)
    data=inputs()
    gates,stats,cuts,weights=bands(data)
    pairs=[(6,2),(6,1),(6,0),(5,2),(5,6),(4,1),(4,2),(3,0),(3,2)]
    report=replay(data,gates,ARMS,pairs)
    ref=read(TEACHER/"metrics.json")
    same(np.array(report["rows"])[:,2],np.array(ref["rows"])[:,ref["names"].index("mean")])
    report.update(code=digest(Path(__file__)),design=digest(OUT/"design.json"),
        teacher=digest(TEACHER/"metrics.json"),replay=digest(Path(__file__).with_name("round26_i1_scores.py")),
        k=K,splits=np.asarray(SPLITS).tolist(),seed=SEED,draws=DRAWS,stats=stats,
        cuts_order=ARMS[:5],cuts=cuts.tolist(),primary_student_coefficients=weights)
    if verify:
        same(report,read(OUT/"metrics.json"))
    else:
        write(OUT/"metrics.json",report)
    print("PASS teacher replay, projection, routing, simultaneous residual check and paired scoring")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=["score","verify"])
    main(ap.parse_args().mode=="verify")
