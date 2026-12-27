"""Exact within-image integration of paired feature controls through local writes."""
import argparse
from itertools import product, combinations
from round39_i1_value import (ROOT, R37, OUT as R39, BUNDLE, Path, np, read, write, check,
    same, digest, dictionary, inputs, schedule, decode, _score, ticks, controls)
from round36_i1_envelope import OUT as R36, runtime

OUT = ROOT / "results/round40/i1_pairing"
NAMES = ["r37_band","student","uniform","mis_clip8","mis_rival","mis_both",
         "r36_cap1","r36_student","r36_uniform"]
COLS = ["teacher_disagreements","actual_alarms","positive_recall_pct","positive_iou_pct"]


def pairing(x,m,requests,student,teacher,fold,records,ref):
    # The three paired interventions reuse the same candidate donor, never labels.
    check(m["columns"][32:].tolist()==["adaptive","removal","scale_mean","rival","s100",
          "s200","control","full","only"],"Descriptor layout")
    groups = [[32,33,34,36,37,38,39,40],[35],list(range(32,41))]
    out = np.broadcast_to(teacher,(3,*teacher.shape)).astype(float).copy()
    sizes = np.zeros_like(requests,int)
    for h,k,_,_,test in schedule(fold):
        t = records[h,k,1]
        for c in range(11):
            ids = np.flatnonzero(test & requests[h,:,c])
            n = len(ids)
            sizes[h,ids,c] = n
            if n<2:
                continue
            raw = x[ids,c]
            for j,cols in enumerate(groups):
                v = np.repeat(raw,n,axis=0)
                v[:,cols] = np.tile(raw[:,cols],(n,1))
                gates = ticks(_score(v,m["full"][h,k])).reshape(n,n)>t
                diag = gates.diagonal()
                check(np.array_equal(diag,teacher[h,ids,c]),"Recipient identity")
                if j==2:
                    same(gates.mean(1),ref[h,ids,c])
                out[j,h,ids,c] = (gates.sum(1)-diag)/float(n-1)
    check(out.shape==(3,*requests.shape),"Shape")
    check(np.array_equal(student[~requests],teacher[~requests]),"Skipped agreements")
    check(np.array_equal(out[:,sizes<=1],np.broadcast_to(teacher[sizes<=1],
          out[:,sizes<=1].shape)) and np.all((out>=0)&(out<=1)),"Singleton and endpoints")
    return out,sizes


def flexible(x,model,fold,area,ref):
    # Use exactly R36's floating-point runtime and cap-one selection.
    old = decode(ref,"gates_hex")
    req = np.zeros_like(old[:,4])
    for h,k,_,_,test in schedule(fold):
        _,t,q = ref["cuts"][h][k]
        for i in np.flatnonzero(test):
            g,ix = runtime(area[i],x[i,:,:32],model["student"][h,k],model["full"][h,k],
                           t,q,1,lambda rows:x[i,rows,32:])
            req[h,i,ix] = True
            check(np.array_equal(old[h,5,i],g),"R36 cap-one replay")
    same(req.sum((1,2)),np.asarray(ref["calls"])[:,1])
    check(np.array_equal(np.where(req,old[:,3],old[:,4]),old[:,5]),"Flexible endpoints")
    return old[:,4],old[:,3],old[:,5],req


def cells(data):
    owner,src,dst,mass,win,loss = data["exchange"]
    out = np.zeros((3,100,11,11),np.int64)
    for a,v in zip(out,(mass,win,loss)):
        np.add.at(a,(owner,src,dst),v.astype(np.int64))
        same(a.sum(),v.sum())
    return out.transpose(1,0,2,3)


def uniform(valid,b,s,t):
    ix = np.flatnonzero(valid)
    options = list(combinations(ix,int(b)))
    gates = np.tile(s,(len(options),1))
    for j,sub in enumerate(options):
        gates[j,list(sub)] = t[list(sub)]
    return gates,np.full(len(options),1/len(options))


def independent(p):
    # For this image every variable bit belongs to a distinct class stratum.
    ix = np.flatnonzero((p>0)&(p<1))
    bits = np.asarray(list(product((0,1),repeat=len(ix))),bool)
    g = np.tile(p==1,(len(bits),1))
    g[:,ix] = bits
    return g,np.prod(np.where(bits,p[ix],1-p[ix]),axis=1)


def score(data,book,i,npos,g,w,t):
    # Conditional on the chosen gates all local decisions are deterministic.
    same(w.sum(),1.)
    active = g[:,:,None] & g[:,None,:]
    mass,win,loss = book[i]
    pred = data["pixels"][i,:11]+(active*mass).sum(1)-(active*mass).sum(2)
    hit = data["tp"][i,:11]+(active*win).sum(1)-(active*loss).sum(2)
    y = data["truth"][i,:11]
    check(((0<=hit)&(hit<=pred)&(hit<=y)).all(),"Local action accounting")
    return w @ np.column_stack([(g!=t).sum(1),((y==0)&g&(pred>=16)).sum(1),
            100*(hit*g/y.clip(1)).sum(1)/npos,100*(hit*g/(pred+y-hit).clip(1)).sum(1)/npos])


def validate():
    for p in ([0.,1.],[.25,.1,1.,0.,.75]):
        g,w = independent(np.array(p))
        same(w@g,np.array(p))
    g,w = uniform(np.ones(4,bool),2,np.zeros(4,bool),np.ones(4,bool))
    same(w@g,np.full(4,.5))
    check(len(g)==6 and (g.sum(1)==2).all(),"Without replacement")


def run(verify):
    validate()
    d = inputs()
    x,_ = dictionary(d["x"])
    with np.load(BUNDLE,allow_pickle=False) as z:
        m = dict(z)
    r36,r37,r39 = [read(folder/"metrics.json") for folder in [R36,R37,R39]]
    check(r39["source"]==digest(R37/"metrics.json") and r37["sources"][BUNDLE.parent.name]==digest(BUNDLE)
          and r39["code"]==digest(Path(__file__).with_name("round39_i1_value.py")),"R39 lineage")
    rec = np.array(r37["records"])
    s,t,q,g,ref,count = controls(x,d["area"],m,d["fold"],rec)
    mis,sizes = pairing(x,m,q,s,t,d["fold"],rec,ref)
    same(count,sizes)
    a,b,c,w = flexible(x,m,d["fold"],d["area"],r36)
    book = cells(d)
    y = d["truth"][:,:11]
    npos = (y>0).sum()
    valid = d["area"]>=16
    rows = np.zeros((6,len(NAMES),4))
    for h in range(6):
        check((sizes[h]>1).sum()==r39["pre_exchange"][h]["swappable"],"Donor coverage")
        same([float(np.where(t[h],1-ref[h],ref[h]).sum()),float(ref[h][y==0].sum()),
              float(100*(ref[h]*d["tp"][:,:11]/y.clip(1)).sum()/npos)],
             r39["pre_exchange"][h]["rows"][2])
        for i in range(100):
            def fixed(bits):
                return bits[None,:],np.ones(1)
            tests = [fixed(g[h,i]),fixed(s[h,i]),uniform(valid[i],q[h,i].sum(),s[h,i],t[h,i]),
                     *[independent(p[h,i]) for p in mis],
                     fixed(c[h,i]),fixed(a[h,i]),uniform(valid[i],w[h,i].sum(),a[h,i],b[h,i])]
            for j,(bits,weight) in enumerate(tests):
                rows[h,j] += score(d,book,i,npos,bits,weight,t[h,i] if j<6 else b[h,i])
        for j,raw,k in [(0,r37,7),(1,r39,2),(6,r36,5),(7,r36,4)]:
            same(rows[h,j,1:3],raw["rows"][h][k][:2])
        same(rows[h,2,0],r39["pre_exchange"][h]["rows"][1][0])
        same(rows[h,6:8,0],np.asarray(r36["vs_same_teacher"])[h,[1,0]])
    # Restore one block at a time in both orders; include interaction symmetrically.
    full,cm,rm,both = rows[:,0],rows[:,3],rows[:,4],rows[:,5]
    clip = ((rm-both)+(full-cm))/2
    rival = ((cm-both)+(full-rm))/2
    same(clip+rival,full-both)
    out = dict(code=digest(Path(__file__)),design=digest(OUT/"design.json"),
               sources={p.name:digest(p/"metrics.json") for p in (R36,R37,R39)},splits=r37["splits"],
               names=NAMES,columns=COLS,rows=rows.tolist(),mean=rows.mean(0).tolist(),
               swappable=(sizes>1).sum((1,2)).tolist(),changed_probability=(mis!=t).sum((2,3)).tolist(),
               restore_clip=clip.tolist(),restore_rival=rival.tolist(),
               interaction=(full-cm-rm+both).tolist())
    if verify:
        same(out,read(OUT/"metrics.json"))
        print("PASS R40 donor and budget enumeration, exact local action expectation and restoration sum")
    else:
        write(OUT/"metrics.json",out)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["score","verify"])
    run(parser.parse_args().mode=="verify")
