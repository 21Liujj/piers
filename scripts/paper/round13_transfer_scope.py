"""Post hoc Area5 scope checks. Read frozen image counts only, never refit."""
import json
from round9_verify import arrays, digest, interval, np, read, weights, check
from round13_transfer_score import ROOT,RELEASE,STAGE1,CLASSES,ALL

OUT=ROOT/"results/round13/transfer"
HISTORY=["original","full_core","full"]
NAMES=["legacy18_raw","legacy18_macro","c4_index_raw","c4_index_affine","c4_index_macro",
       "legacy18_balanced","c4_index_balanced"]+HISTORY
PAIRS=[("c4_index_macro",a) for a in NAMES if a!="c4_index_macro"]+[
    ("c4_index_raw","legacy18_raw"),("legacy18_macro","legacy18_raw"),
    ("c4_index_raw","original"),("c4_index_raw","full"),
    ("c4_index_balanced","legacy18_balanced"),("c4_index_balanced","c4_index_raw"),
    ("c4_index_balanced","full"),("c4_index_balanced","legacy18_raw")]


def study(h,g):
    rooms,inv=np.unique(g,return_inverse=True)
    n=len(rooms)
    check(n>1,"At least two room-name groups")
    w=weights(n)[:,inv]
    loo=(1-np.eye(n))[:,inv]
    tp=np.diagonal(h,axis1=2,axis2=3)
    union=h.sum(2)+h.sum(3)-tp
    x=np.stack([tp,union],axis=2).reshape(len(h),-1)
    def metric(rows):
        z=(rows@x).reshape(len(rows),len(NAMES),2,8)
        return 100*(z[:,:,0]/z[:,:,1].clip(1)).mean(2)
    scores,left=metric(w),metric(loo)
    pairs={}
    for a,b in PAIRS:
        i,j=NAMES.index(a),NAMES.index(b)
        delta=left[:,i]-left[:,j]
        pairs[a+"-"+b]=dict(pp=interval(scores[:,i]-scores[:,j]),
            omit_one_min=float(delta.min()),omit_one_max=float(delta.max()),
            positive_after_omission=int((delta>0).sum()))
    return dict(images=len(h),rooms=n,mIoU=dict(zip(NAMES,scores[0].tolist())),comparisons=pairs)


def main():
    report=read(OUT/"metrics.json")
    check(digest(OUT/"paired.npz")==report["paired"],"Changed transfer archive")
    z=arrays(OUT/"paired.npz")
    old=arrays(RELEASE/"paired_confusions.npz")
    prior=arrays(OUT.parent/"indoor/paired.npz")
    cfg=read(RELEASE/"indoor_protocol.json")
    check(cfg["classes"]==CLASSES and cfg["checkpoint_sha256"]==STAGE1
          and set(old["image_ids"])==set(z["ids"]) and z["arms"].tolist()==ALL,"Model or images changed")
    idx=[old["image_ids"].tolist().index(k) for k in z["ids"]]
    historical=np.stack([old[m][idx] for m in HISTORY],axis=1)
    check(historical[:,:,:,8].sum()==0 and
          np.all(historical.sum(3)==z["hist"][:,:1].sum(3)),"Label masses or abstention mismatch")
    h=np.concatenate([z["hist"][:,[ALL.index(k) for k in NAMES[:-3]]],historical[:,:,:,:8]],axis=1)
    seen=np.isin(z["ids"],prior["ids"])
    check(len(seen)==373 and seen.sum()==len(prior["ids"])==134,"Earlier Area5 subset changed")
    output={key:study(h[select],z["groups"][select]) for key,select in {
        "all":np.ones(len(h),bool),"earlier_134":seen,"remaining_239":~seen}.items()}
    for key,val in output["all"]["comparisons"].items():
        if key in report["mIoU"]["delta"]:
            np.testing.assert_allclose(val["pp"],report["mIoU"]["delta"][key],atol=1e-8,rtol=0)
    print(json.dumps(output,allow_nan=False,indent=2))


if __name__=="__main__":
    main()
