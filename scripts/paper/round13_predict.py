"""One SPAN8 panorama using the released LoRA and an optional R13 output adapter."""
import argparse
import json
from pathlib import Path
from PIL import Image
import numpy as np
from round13_indoor import ROOT, W, H, CLASSES, digest, require, read, cost
from round13_transfer import ARMS, Posterior
from round13_transfer_score import ALL, METHODS, encode, design


def apply(prob,hard,params,method):
    if method in ("raw","temperature"):
        return hard
    logp=encode(prob.reshape(len(CLASSES),-1).T.copy())
    features=design(logp)
    base=logp*np.float32(params["beta"])
    weights=np.asarray(params["affine" if method=="macro" else method],dtype=np.float32)
    require(weights.shape==(1 if method=="bias" else 9,8),"Invalid calibrator")
    logits=base+features[:,:len(weights)]@weights
    if method=="macro":
        logits=logits+np.asarray(params["macro"],dtype=np.float32)
    require(np.isfinite(logits).all(),"Nonfinite logits")
    return logits.argmax(1).astype(np.uint8).reshape(H,W)


def run(opt):
    require(not opt.output.exists() and opt.output.suffix.lower()==".png","Choose a new PNG path")
    with Image.open(opt.image) as f:
        require(f.size==(W,H),"Need a 1024x512 panorama")
        rgb=np.asarray(f.convert("RGB"))
    if opt.method!="raw":
        spec=read(opt.model)
        require(spec["code"]==digest(Path(__file__).with_name("round13_transfer_score.py"))
                and spec["methods"]==METHODS,"Adapter source changed")
        params=spec["params"][opt.arm]
    else:
        params=None
    model=Posterior(opt.weights)
    p,hard,_=model.export(rgb,opt.arm)
    pred=apply(p,hard,params,opt.method)
    if opt.verify_npz:
        with np.load(opt.verify_npz,allow_pickle=False) as z:
            ref=z["pred"][ALL.index(opt.arm+"_"+opt.method)]
        require(np.array_equal(ref,pred),"Output differs from the archived prediction")
    opt.output.parent.mkdir(exist_ok=True,parents=True)
    with opt.output.open("xb") as out:
        Image.fromarray(pred).save(out,format="PNG")
    with Image.open(opt.output) as img:
        require(np.array_equal(np.array(img),pred),"PNG roundtrip failed")
    calls,tokens=cost(opt.arm)
    print(json.dumps(dict(arm=opt.arm,method=opt.method,calls=calls,tokens=tokens,
          checkpoint=digest(opt.weights),rgb=digest(opt.image),verified=bool(opt.verify_npz),
          adapter=digest(opt.model) if params is not None else None,
          counts=dict(zip(CLASSES,np.bincount(pred.ravel(),minlength=8).tolist())),
          png=digest(opt.output)),allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=Path,required=True,help="Released indoor stage-1 checkpoint")
    parser.add_argument("--model",type=Path,default=ROOT/"results/round13/transfer/model.json")
    parser.add_argument("--arm",choices=ARMS,default="c4_index")
    parser.add_argument("--method",choices=METHODS,default="macro")
    parser.add_argument("--image",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--verify-npz",type=Path,help="Optional matching file in transfer/decisions")
    run(parser.parse_args())
