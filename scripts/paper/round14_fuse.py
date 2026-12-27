"""Frozen indoor I1 and an image-conditioned two-class query allocation."""
import sys
from pathlib import Path
from functools import lru_cache
import numpy as np
from round13_indoor import ROOT,CLASSES,read,require,digest
from round13_transfer_score import design,encode

sys.path.insert(0,str(ROOT/"scripts/piers"))
ASSETS=ROOT/"results/indoor_matched20261112"


@lru_cache(None)
def param14():
    path=ROOT/"results/round13/transfer/model.json"
    if not path.exists():
        path=ROOT/"runs/round13/transfer/model.json"
    return read(path)["params"]["c4_index"]


def posterior14(p,hard,macro):
    if not macro:
        return p,hard
    par=param14()
    x=encode(p.reshape(8,-1).T.copy())
    z=x*np.float32(par["beta"])+design(x)@np.asarray(par["affine"],np.float32)
    z+=np.asarray(par["macro"],np.float32)
    y=z.argmax(1).astype(np.uint8).reshape(hard.shape)
    z-=z.max(1,keepdims=True)
    np.exp(z,out=z)
    z/=z.sum(1,keepdims=True)
    return np.ascontiguousarray(z.T.reshape(p.shape)),y


def choose14(p,y,top2):
    if not top2:
        return list(range(8))
    # Potential corrections under the teacher: expected mass of missed pixels.
    utility=p.sum((1,2),dtype=np.float64)-np.bincount(y.ravel(),
        weights=np.take_along_axis(p,y[None],axis=0).ravel(),minlength=8)
    return sorted(np.argsort(-utility,kind="stable")[:2].tolist())


def prepare14():
    import cv2
    cv2.setNumThreads(1)
    from indoor_matched_predictor import load_calibrator
    from indoor_matched_gate import proposals
    from indoor_matched_features import build_context
    from indoor_matched_soft import soft_correct
    from indoor_matched_bidirectional import prepare,bounded_text_fusion
    class Pair:
        def __init__(self):
            self.text=load_calibrator(ASSETS/"calibrators/text_only.npz")
            self.teacher=load_calibrator(ASSETS/"calibrators/teacher_only.npz")

        def predict_np(self,x):
            p=self.text.predict_np(x)
            p[:,1]=self.teacher.predict_np(x)[:,1]
            return p
    return (Pair(),read(ASSETS/"indoor_protocol.json")["I1_gate"],build_context,proposals,
            soft_correct,prepare,bounded_text_fusion)


def apply14(cfg,meta,masks,probs,mask,top2):
    pair,gate,context,propose,correct,prepare,guide=cfg
    if top2:
        chosen=choose14(probs,mask,True)
        queries=[q for q in meta["queries"] if q["ontology"]["map13"] in chosen]
        keep={q["query_id"] for q in queries}
        rows=[r for r in meta["candidates"] if r["query_id"] in keep]
        masks=masks[[r["mask_index"] for r in rows]]
        meta=dict(meta,queries=queries,candidates=[dict(r,mask_index=i) for i,r in enumerate(rows)])
    ctx=context(meta,masks,probs,mask)
    arrays,_=propose(ctx,pair,gate)
    lab,weight=arrays["label"],arrays["weight"]
    pred,_,_,_=correct(ctx.probs,mask,lab,weight,(lab!=255)&(weight>0))
    qmeta={q["query_id"]:q for q in meta["queries"]}
    records=prepare(meta,masks,ctx.probs,qmeta)
    guided,_=guide(records,ctx.probs,list(qmeta),alpha=.5,gated=True)
    require(len(guided)==len(qmeta) and pred.shape==mask.shape,"Incomplete I1 outputs")
    return pred
