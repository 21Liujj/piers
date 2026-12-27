"""Post-hoc R11 sensitivity to evaluating only four shared GT rows.

No model reruns. All original 13 predictions remain in the confusion matrices.
"""
import json
from round13_wild_score import (ROOT,ARMS,CHANNELS,PRIMARY,arrays,check,contrast,
                                 digest,np,read,weights)


def evaluate(part):
    def load(name):
        folder=ROOT/"results/round11"/name
        file=folder/f"{part}_paired.npz"
        check(digest(file)==read(folder/"metrics.json")[part]["paired"],"Archive changed")
        return arrays(file)
    a,b=load("lite"),load("cyclic")
    n=len(a["ids"])
    check(all(np.array_equal(a[k],b[k]) for k in ("ids","groups","regions"))
          and len(set(a["groups"]))==n and a["regions"][0]=="full"
          and [a["arms"][0],*b["arms"]]==ARMS,"Unmatched R11 controls")
    h=np.concatenate([a["hist"][:,:1,0],b["hist"][:,:,0]],axis=1).reshape(n,5,13,13)
    check(np.all(h.sum(-1)==h[:,:1].sum(-1)),"Unpaired GT counts")
    w=weights(n)

    def iou(cm,cols):
        t=cm[:,:,np.arange(len(cols)),cols]
        u=cm.sum(3)+cm.sum(2)[:,:,cols]-t
        def total(x):
            return (w@x.reshape(n,-1)).reshape(len(w),5,len(cols))
        return 100*total(t)/total(u).clip(1)

    all13=iou(h,list(range(13)))
    restricted=iou(h[:,:,CHANNELS],CHANNELS).mean(2)
    ordinary=all13[:,:,CHANNELS].mean(2)
    rest=all13[:,:,2:11].mean(2)
    macro=all13.mean(2)
    # Reintroducing the other nine rows adds false positives to shared unions.
    penalty=restricted-ordinary
    check(np.all(penalty>=-1e-10) and np.allclose(macro,(4*(restricted-penalty)+9*rest)/13),
          "Metric partition identity")
    values=dict(restricted4=restricted,penalty=penalty,other9=rest,full13=macro)
    table={k:contrast(x) for k,x in values.items()}
    for pair in PRIMARY:
        np.testing.assert_allclose(table["full13"][pair],
            read(ROOT/"results/round11/cyclic/metrics.json")[part]["full"]["delta_pp"][pair],
            atol=1e-8,rtol=0)
    return dict(groups=n,valid_four=int(h[:,0,CHANNELS].sum()),
        mIoU_four=dict(zip(ARMS,restricted[0].tolist())),
        delta_pp={pair:{k:t[pair] for k,t in table.items()} for pair in PRIMARY})


if __name__=="__main__":
    print(json.dumps({k:evaluate(k) for k in ("syn","replica","dense")},indent=2,allow_nan=False))
