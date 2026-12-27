"""R21 matched cyclic occlusions. Predictions only, same R18 image processor."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from round18_clip_extract import (ROOT, PROMPTS, NAMES, MEAN, STD, source, load,
                                  require, digest)

OUT = ROOT/"runs/round21/i1_control"
PREV = ROOT/"runs/round18/i1_clip/paired.npz"
SHIFTS = np.arange(0,360,40,dtype=np.int64)


def main(weights,batch):
    import open_clip
    import torch
    import torch.nn.functional as F
    require(batch>0 and not OUT.exists(), "Bad batch or frozen output")
    with np.load(PREV,allow_pickle=False) as z:
        old = dict(z)
    rows = source("index10")
    prompts = [p.format(c) for c in NAMES for p in PROMPTS]
    require(old["prompts"].tolist()==prompts and old["weights"].item()==digest(weights)
            and old["code"].item()==digest(Path(__file__).with_name("round18_clip_extract.py"))
            and old["open_clip"].item()==open_clip.__version__ and old["torch_version"].item()==str(torch.__version__),
            "CLIP source mismatch")
    model = open_clip.create_model("ViT-B-32",pretrained=str(weights),device="cuda").eval()
    tokenize = open_clip.get_tokenizer("ViT-B-32")
    mean,std = (torch.tensor(x,device="cuda").view(1,3,1,1) for x in (MEAN,STD))
    cosine,overlap = [],[]
    with torch.inference_mode(), ThreadPoolExecutor(6) as pool:
        text = model.encode_text(tokenize(prompts).cuda(),normalize=True)
        text = F.normalize(text.view(11,len(PROMPTS),-1).mean(1),dim=1)
        def submit(i):
            return [pool.submit(load,r) for r in rows[i:i+batch]]
        next_batch = submit(0)
        for i in range(0,len(rows),batch):
            jobs,next_batch = next_batch,submit(i+batch)
            pics,masks,meta = zip(*(f.result() for f in jobs))
            for j,d in enumerate(meta):
                require(all(np.array_equal(old[k][i+j],v) for k,v in d.items()),"R18 crop changed")
            x = torch.from_numpy(np.concatenate(pics)).cuda().permute(0,3,1,2).float().div_(255)
            x = (x-mean)/std
            m = torch.from_numpy(np.concatenate(masks)).cuda()
            controls = torch.stack([m.roll(int(dx),2) for dx in SHIFTS],1)
            require(bool((controls.sum((2,3))==m.sum((1,2))[:,None]).all()),"Area changed")
            overlap.append((controls & m[:,None]).sum((2,3)).view(len(meta),11,-1).cpu().numpy())
            v = (x[:,None]*(~controls[:,:,None])).flatten(0,1)
            v = F.interpolate(v,size=(224,224),mode="bicubic",align_corners=False,antialias=True)
            cosine.append((model.encode_image(v,normalize=True)@text.T).view(len(meta),11,-1,11).cpu().numpy())
            print(i+len(meta),len(rows),flush=True)
    sim = np.concatenate(cosine)
    error = np.max(np.abs(sim[:,:,0]-old["sim"][:,:,1]))
    print("max_abs_replay",error,flush=True)
    require(np.isfinite(sim).all() and error<2e-5,"R18 erased replay changed")
    OUT.mkdir(exist_ok=False,parents=True)
    with (OUT/"paired.npz").open("xb") as f:
        np.savez_compressed(f,ids=old["ids"],sim=sim,n=old["n"],overlap=np.concatenate(overlap),
                            shifts=SHIFTS,weights=old["weights"],code=digest(Path(__file__)),
                            source=digest(PREV))
    print("PASS",sim.shape,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights",type=Path,required=True)
    ap.add_argument("--batch",type=int,default=4)
    args=ap.parse_args()
    main(args.weights,args.batch)
