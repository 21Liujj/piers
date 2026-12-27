"""Post hoc 13-class discrepancy audit from frozen R9 contingency tables."""
from pathlib import Path
import json
from round9_verify import arrays, check, close, digest, interval, np, read, weights

REF = Path(__file__).resolve().parents[2] / "results/round9"
CLASSES = ("road", "sidewalk", "building", "wall", "fence", "pole", "traffic light",
           "traffic sign", "vegetation", "terrain", "sky", "person", "car")


def class_summary(part):
    ref = REF/"i2_rope"
    file = ref/(part+"_paired.npz")
    old = read(ref/"metrics.json")
    check(old["hist_order"]==["dense","1024","indexed"]
          and digest(file)==old[part]["paired"],"Historical controls")
    z = arrays(file)
    n = len(z["groups"])
    check(len(set(z["groups"]))==n==old[part]["groups"],"Unpaired groups")
    h = z["hist"][:,1:].reshape(n,2,13,13)
    check(np.array_equal(h[:,0].sum(-1),h[:,1].sum(-1)),"Truth labels differ")
    w = weights(n)
    def pool(x):
        return (w @ x.reshape(n,-1)).reshape(len(w),2,13)
    t = pool(np.diagonal(h,axis1=2,axis2=3))
    f = pool(h.sum(-2))-t
    u = pool(h.sum(-1))+f
    iou = t/u.clip(1)
    dt,df = t[:,1]-t[:,0], f[:,1]-f[:,0]
    tp_effect = 100*dt/u[:,1].clip(1)
    fp_effect = -100*iou[:,0]*df/u[:,1].clip(1)
    change = 100*(iou[:,1]-iou[:,0])
    close(tp_effect+fp_effect,change,"Class IoU identity")
    close(dt.sum(1),-df.sum(1),"Single-label disagreement")
    close(interval(change.mean(1)),old[part]["delta_pp"]["indexed-1024"],"R9 mIoU")
    detail = {name:dict(tp_change=int(dt[0,j]),fp_change=int(df[0,j]),
                        old_union=int(u[0,0,j]),new_union=int(u[0,1,j]),
                        class_iou_pp=interval(change[:,j]),tp_term_pp=interval(tp_effect[:,j]),
                        fp_term_pp=interval(fp_effect[:,j]))
              for j,name in enumerate(CLASSES)}
    return dict(n=n,net_pixels=int(dt[0].sum()),
                pixel_accuracy_pp=interval(100*dt.sum(1)/pool(h.sum(-1))[:,0].sum(1)),
                mIoU_pp=interval(change.mean(1)),tp_term_pp=interval(tp_effect.mean(1)),
                fp_term_pp=interval(fp_effect.mean(1)),classes=detail)


if __name__=="__main__":
    rows=read(REF/"views/protocol.json")["rows"]
    check({tuple(r["classes"]) for r in rows if r["part"]=="dense"}=={CLASSES},"Taxonomy")
    print(json.dumps({part:class_summary(part) for part in ("syn","dense")},indent=2,allow_nan=False))
