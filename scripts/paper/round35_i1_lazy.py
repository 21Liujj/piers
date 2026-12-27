"""Export and check the R34 on-demand implementation against the archived teacher."""
import argparse
from round33_i1_merge import (OUT as MERGE, R26, ROOT, Path, np, read, write, digest, same, check,
    SPLITS, decode, inputs, schedule, decide, replay, predict, dictionary, fit_merge, COLS)
from round34_i1_defer import OUT as DEFER, project, K
from round35_i1_gate import predict_one, select

OUT=ROOT/"results/round35/i1_lazy"
BUNDLE=OUT/"evaluation.npz"
ARMS=["semantic31","centered32","full","lazy_full","merged","lazy_merged"]


def to_raw(coef):
    mu,sd,b,c=np.split(coef,[32,64,97])
    beta=np.stack((b,c))
    slopes=beta[:,1:]/sd
    return np.column_stack((beta[:,0]-slopes@mu,slopes))


def export(data,x,mapping,verify):
    """No held-out label is supplied to a fitted model or cutoff."""
    student=np.empty((6,5,2,33))
    full=np.empty((6,5,15,2,42))
    merged=np.empty((6,5,2,42))
    cut=np.empty((6,5,2))
    radius=np.empty_like(cut)
    neg=data["truth"][:,:11]==0
    area=data["area"]
    old=read(DEFER/"metrics.json")
    ref=read(MERGE/"metrics.json")
    check(ref["features"]==COLS and old["k"]==K,"Feature order or calibration rank")
    for h,k,tr,cal,te in schedule(data["fold"]):
        fitted=fit_merge(data,tr,x,mapping)
        full[h,k]=fitted["individual"]
        merged[h,k]=fitted["coef"]
        same(merged[h,k],ref["coefficients"][h][k])
        base=data["x"]["24_centered32"]
        _,v,_,params=predict(base,tr,data["counts"][tr])
        s,coef=project(base,tr,v,params,fitted["mean"][tr])
        student[h,k]=to_raw(coef)
        if h==0:
            same(coef,old["primary_student_coefficients"][f"test{k}_32"])
        for j,name in enumerate(("mean","merged")):
            target=fitted[name]
            _,_,c=decide(target,area,neg,cal,te)
            same(c,ref["cuts"][h][j][k])
            cut[h,k,j]=c[0]
            err=np.abs(s[cal].round(7)-target[cal].round(7))
            radius[h,k,j]=np.sort(np.where(area[cal]>=16,err,0.).max(1))[K-1]
        same(radius[h,k,0],old["stats"]["q"][h][1][k])
    arrays=dict(student=student,full=full,merged=merged,threshold=cut,radius=radius,
                fold=data["fold"],splits=np.asarray(SPLITS),columns=np.asarray(COLS))
    if not verify:
        with BUNDLE.open("xb") as f:
            np.savez_compressed(f,**arrays)
    with np.load(BUNDLE,allow_pickle=False) as saved:
        check(set(saved.files)==set(arrays),"Export schema")
        for key,z in arrays.items():
            if key=="columns":
                check(np.array_equal(saved[key],z),"Column ordering")
            else:
                same(saved[key],z)


def sparse_run(area,cheap,extra,weights):
    """Emulate a store with no records for skipped queries. No labels or gate references."""
    results=np.zeros((6,2,100,11),bool)
    requested=np.zeros_like(results)
    reads=np.zeros_like(results,dtype=np.uint8)
    for h in range(6):
        for i,k in enumerate(weights["fold"]):
            student=weights["student"][h,k]
            for j,name in enumerate(("full","merged")):
                cut=weights["threshold"][h,k,j]
                q=weights["radius"][h,k,j]
                _,planned=select(area[i],cheap[i],student,cut,q)
                # Gather the nine stored descriptors only at the indices just selected.
                store={int(c):extra[i,c].copy() for c in planned}
                def fetch(indices):
                    check(len(indices)>0 and set(indices)==set(store),"Request set")
                    reads[h,j,i,indices]+=1
                    return np.stack([store.pop(int(c)) for c in indices])
                gate,ask=predict_one(area[i],cheap[i],student,weights[name][h,k],cut,q,fetch)
                check(not store and np.array_equal(planned,ask),"Missing or duplicate query")
                results[h,j,i]=gate
                requested[h,j,i,ask]=True
    check(np.array_equal(reads,requested.astype(np.uint8)),"Unexpected feature access")
    return results,requested


def unit():
    a=np.full(11,16)
    x=np.zeros((11,32))
    def forbidden(idx):
        raise AssertionError("Unexpected full query")
    g,ask=predict_one(a,x,np.zeros((2,33)),None,1.,0.,forbidden)
    check(not g.any() and not len(ask),"No-referral edge")
    g,ask=predict_one(a,x,np.zeros((2,33)),np.zeros((2,42)),-np.log(2).round(7),
                      0.,lambda ids:np.zeros((len(ids),9)))
    check(not g.any() and len(ask)==11,"Exact threshold tie")
    a[0]=15
    g,ask=predict_one(a,x,np.zeros((2,33)),np.zeros((15,2,42)),-1.,1.,
                      lambda ids:np.zeros((len(ids),9)))
    check(not g[0] and g[1:].all() and len(ask)==10,"Area eligibility")


def run(verify):
    unit()
    data=inputs()
    x,mapping=dictionary(data["x"])
    export(data,x,mapping,verify)
    with np.load(BUNDLE,allow_pickle=False) as f:
        bundle=dict(f)
    lazy,asks=sparse_run(data["area"],x[:,:,:32],x[:,:,32:],bundle)
    # Open evaluation references only after constructing the runtime decisions.
    old=read(DEFER/"metrics.json")
    r=read(MERGE/"metrics.json")
    orig=decode(r,"gates_hex")
    check(np.array_equal(lazy[:,0],decode(old,"gates_hex")[:,old["names"].index("defer32")]),
          "R34 gate mismatch")
    shape=old["stats"]["requests_shape"]
    decoded=np.unpackbits(np.frombuffer(bytes.fromhex(old["stats"]["requests_hex"]),np.uint8))
    check(np.array_equal(asks[:,0],decoded[:np.prod(shape)].reshape(shape)[:,1]),"R34 request drift")
    gates=np.stack([orig[:,0],orig[:,1],orig[:,2],lazy[:,0],orig[:,3],lazy[:,1]],1)
    result=replay(data,gates,ARMS,[(3,2),(5,2),(5,4),(5,1)])
    same(np.array(result["rows"])[:,[0,1,2,4]],np.array(r["rows"])[:,:4])
    check(int((data["area"]>=16).sum())==955,"Support")
    diff=lazy!=orig[:,2:4]
    result.update(code=digest(Path(__file__)),gate=digest(Path(__file__).with_name("round35_i1_gate.py")),
        references={p.name:digest(p/"metrics.json") for p in (R26,MERGE,DEFER)},
        design=digest(OUT/"design.json"),bundle=digest(BUNDLE),splits=np.asarray(SPLITS).tolist(),
        extra_columns=COLS[32:],lookup_order=["full","merged"],eligible=955,
        lookup_count=asks.sum((2,3)).tolist(),no_lookup_images=(~asks.any(3)).sum(2).tolist(),
        vs_own_teacher=diff.sum((2,3)).tolist(),vs_R26=(lazy!=orig[:,2:3]).sum((2,3)).tolist(),
        bytes_per_fold={name:int(bundle[name][0,0].nbytes) for name in ("student","full","merged")})
    if verify:
        same(result,read(OUT/"metrics.json"))
    else:
        write(OUT/"metrics.json",result)
    print("PASS exported heads, one-image callback, absent skipped rows, R34 requests and gating")
    print(result["lookup_count"],result["vs_R26"],result["vs_own_teacher"])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=["score","verify"])
    run(ap.parse_args().mode=="verify")
