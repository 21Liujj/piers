"""Choose by predicted support before CLIP. Replay against R22 only after inference."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from round22_scale_extract import (ROOT, OUT as PRIOR, SIZES, MEAN, STD, NAMES, PROMPTS,
                                 source, load, square, require, digest)

OUT = ROOT/"runs/round24/i1_adaptive"


def run(weights,batch):
    import open_clip
    import torch
    import torch.nn.functional as F
    require(not OUT.exists() and batch>0,"Frozen output or invalid batch")
    rows = source("index10")
    model = open_clip.create_model("ViT-B-32",pretrained=str(weights),device="cuda").eval()
    tok = open_clip.get_tokenizer("ViT-B-32")
    prompts = [p.format(c) for c in NAMES for p in PROMPTS]
    mean,std = (torch.tensor(x,device="cuda").view(1,3,1,1) for x in (MEAN,STD))
    sizes = torch.tensor(SIZES,device="cuda").square()
    blocks = []
    with torch.inference_mode(), ThreadPoolExecutor(6) as pool:
        text = model.encode_text(tok(prompts).cuda(),normalize=True)
        text = F.normalize(text.view(11,len(PROMPTS),-1).mean(1),dim=1)
        def submit(i):
            return [pool.submit(load,r) for r in rows[i:i+batch]]
        next_batch = submit(0)
        for i in range(0,len(rows),batch):
            jobs,next_batch = next_batch,submit(i+batch)
            ims,ps = zip(*(j.result() for j in jobs))
            images = torch.from_numpy(np.stack(ims)).cuda()
            y = torch.from_numpy(np.stack(ps)).cuda().float().argmax(1)
            area = (y[:,None]==torch.arange(11,device=y.device)[None,:,None,None]).sum((2,3))
            crops = [square(torch,images,y,L) for L in SIZES]
            n = torch.stack([item[2] for item in crops],2)
            choice = (2*n.double()/(area[:,:,None]+sizes)).argmax(2)
            best = torch.gather(n,2,choice[:,:,None]).squeeze(2)
            views = torch.empty((choice.numel(),2,3,224,224),device="cuda")
            for j,(pics,mask,*_) in enumerate(crops):
                take = choice.flatten()==j
                if not take.any():
                    continue
                x = (pics[take].float()/255-mean)/std
                v = torch.stack((x,x*(~mask[take])),1).flatten(0,1)
                resize = F.interpolate(v,size=(224,224),mode="bicubic",align_corners=False,antialias=True)
                views[take] = resize.view(-1,2,3,224,224)
            scores = model.encode_image(views.flatten(0,1),normalize=True)@text.T
            sim = scores.view(len(jobs),11,2,11)
            blocks.append([v.cpu().numpy() for v in (choice,area,best,sim)])
            print("images",i+len(jobs),flush=True)
    choice,area,best,sim = (np.concatenate(col) for col in zip(*blocks))
    ids = [r[1] for r in rows]
    with np.load(PRIOR/"paired.npz",allow_pickle=False) as old:
        require(ids==old["ids"].tolist() and digest(weights)==old["weights"].item(),"Sources")
        n = old["n"]
        ref = np.argmax(2*n/(area[:,:,None]+np.square(SIZES)),axis=2)
        ix = np.arange(len(ids))[:,None],np.arange(11)[None,:],ref
        err = np.max(np.abs(old["sim"][ix]-sim))
        require(np.array_equal(ref,choice) and np.array_equal(best,n[ix])
                and err<2e-5 and np.isfinite(sim).all(), "R22 replay changed")
    OUT.mkdir(parents=True,exist_ok=False)
    with (OUT/"paired.npz").open("xb") as f:
        np.savez_compressed(f,ids=ids,sim=sim,n=best,area=area,choice=choice,
                            weights=digest(weights),source=digest(PRIOR/"paired.npz"),
                            code=digest(Path(__file__)))
    print("PASS",sim.shape,err,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights",type=Path,required=True)
    ap.add_argument("--batch",type=int,default=6)
    args=ap.parse_args()
    run(args.weights,args.batch)
