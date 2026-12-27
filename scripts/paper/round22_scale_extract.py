"""Label-free CLIP at three exact maximum-support cyclic square windows."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from round18_clip_extract import (ROOT, SRC, source, MEAN, STD, NAMES, PROMPTS, require, digest)

OUT = ROOT/"runs/round22/i1_scale"
PREV = ROOT/"runs/round18/i1_clip/paired.npz"
SIZES = (100,200,400)


def load(row):
    _,k,path,rgb,ref = row
    file = SRC/(k+".npz")
    require(digest(Path(path))==rgb and digest(file)==ref,"Unmatched sources")
    with Image.open(path) as im, np.load(file,allow_pickle=False) as z:
        return np.asarray(im.convert("RGB")), z["index10"]


def square(torch, images, y, width):
    # The prefix sums fit in int32 even after appending a partial wrap.
    classes = torch.arange(11,device=y.device)
    masks = (y[:,None] == classes[None,:,None,None])
    extended = torch.cat((masks,masks[:,:,:,:width-1]),3)
    def windows(x, axis):
        sums = x.cumsum(axis, dtype=torch.int32)
        diff = sums.narrow(axis,width,sums.size(axis)-width)-sums.narrow(axis,0,sums.size(axis)-width)
        return torch.cat((sums.narrow(axis,width-1,1),diff),axis)
    counts = windows(windows(extended,2),3)
    n,pos = counts.flatten(2).max(2)
    y0,x0 = pos//y.size(-1),pos%y.size(-1)
    yidx = y0[:,:,None,None]+torch.arange(width,device=y.device)[:,None]
    xidx = (x0[:,:,None,None]+torch.arange(width,device=y.device)[None,:])%y.size(-1)
    batch = torch.arange(len(y),device=y.device)[:,None,None,None]
    m = (y[batch,yidx,xidx]==classes[None,:,None,None])
    require(torch.equal(m.sum((2,3)),n.long()),"Window count mismatch")
    im = images[batch,yidx,xidx].flatten(0,1).permute(0,3,1,2)
    return im,m.flatten(0,1)[:,None],n.long(),x0,y0


def run(weights,batch):
    import open_clip
    import torch
    import torch.nn.functional as F
    with np.load(PREV,allow_pickle=False) as z:
        ref = dict(z)
    rows = source("index10")
    prompts = [p.format(c) for c in NAMES for p in PROMPTS]
    require(batch>0 and not OUT.exists() and ref["prompts"].tolist()==prompts
            and digest(weights)==ref["weights"].item() and [r[1] for r in rows]==ref["ids"].tolist()
            and open_clip.__version__==ref["open_clip"].item() and torch.__version__==ref["torch_version"].item(),
            "Input identity")
    model = open_clip.create_model("ViT-B-32",pretrained=str(weights),device="cuda").eval()
    tokenize = open_clip.get_tokenizer("ViT-B-32")
    mean,std = (torch.tensor(x,device="cuda").view(1,3,1,1) for x in (MEAN,STD))
    blocks = []
    with torch.inference_mode(), ThreadPoolExecutor(6) as pool:
        text = model.encode_text(tokenize(prompts).cuda(),normalize=True)
        text = F.normalize(text.view(11,len(PROMPTS),-1).mean(1),dim=1)
        def submit(i):
            return [pool.submit(load,r) for r in rows[i:i+batch]]
        next_batch = submit(0)
        for i in range(0,len(rows),batch):
            jobs,next_batch = next_batch,submit(i+batch)
            ims,ps = zip(*(j.result() for j in jobs))
            images = torch.from_numpy(np.stack(ims)).cuda()
            y = torch.from_numpy(np.stack(ps)).cuda().float().argmax(1)
            views = []
            for width in SIZES:
                pics,m,n,x0,y0 = square(torch,images,y,width)
                x = (pics.float()/255-mean)/std
                v = torch.stack((x,x*(~m)),1).flatten(0,1)
                v = F.interpolate(v,size=(224,224),mode="bicubic",align_corners=False,antialias=True)
                sim = (model.encode_image(v,normalize=True)@text.T).view(len(jobs),11,2,11)
                views.append((n,x0,y0,sim))
            blocks.append([torch.stack(col,2).cpu().numpy() for col in zip(*views)])
            print(i+len(jobs),flush=True)
    n,x0,y0,sim = (np.concatenate(col) for col in zip(*blocks))
    delta = np.max(np.abs(ref["sim"][:,:,:2]-sim[:,:,2]))
    require(np.array_equal(ref["n"],n[:,:,2]) and np.array_equal(ref["start"],x0[:,:,2])
            and np.isfinite(sim).all() and delta<2e-5,"R18 control drift")
    OUT.mkdir(parents=True,exist_ok=False)
    with (OUT/"paired.npz").open("xb") as f:
        np.savez_compressed(f,ids=ref["ids"],n=n,x0=x0,y0=y0,sim=sim,sizes=SIZES,source=digest(PREV),
                            weights=ref["weights"],code=digest(Path(__file__)))
    print("PASS",sim.shape,delta,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights",type=Path,required=True)
    ap.add_argument("--batch",type=int,default=6)
    args=ap.parse_args()
    run(args.weights,args.batch)
