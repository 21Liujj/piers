"""RGB-only CLIP features on frozen d18. readgt is a separate step after freezing."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np
from PIL import Image
from round20_wild_predict import RGB, ROOT, OUT, manifest, require, digest, save, CHECKPOINT
from round18_clip_extract import MEAN, STD, NAMES, PROMPTS, evidence, read
from round19_i1_domain import geometry

DEST = ROOT/"runs/round20/i1_wild"
VIEW = DEST/"views.npz"


def get(r, refs):
    key = r["key"]
    path = RGB/(str(r["id"])+".png")
    y = np.load(OUT/(key+".npy"), allow_pickle=False)
    require(digest(path)==r["rgb"] and sha256(y.tobytes()).hexdigest()==refs[key], "Drift")
    with Image.open(path) as f:
        im = np.asarray(f.convert("RGB"))
    require(sha256(im.tobytes()).hexdigest()==r["pixels"], "Wrong pixels")
    x, m, start, n, area = evidence(im, y)
    return x, m, dict(ids=key, n=n, area=area, geom=geometry(y), start=start,
                      rgb=r["rgb"], pred_sha=refs[key], pixels=r["pixels"])


def extract(weights, batch):
    import torch
    import open_clip
    import torch.nn.functional as F
    protocol = read(OUT/"protocol.json")
    frozen = read(OUT/"frozen.json")
    rows = protocol["rows"]
    require(digest(OUT/"protocol.json")==frozen["protocol"] and protocol["checkpoint"]==CHECKPOINT
            and len(rows)==len(frozen["records"])==400 and batch>0, "Missing frozen cohort")
    DEST.mkdir(parents=True,exist_ok=False)
    model = open_clip.create_model("ViT-B-32", pretrained=str(weights),device="cuda").eval()
    prompts = [p.format(c) for c in NAMES for p in PROMPTS]
    tok = open_clip.get_tokenizer("ViT-B-32")
    mean, std = (torch.tensor(x,device="cuda").view(1,3,1,1) for x in (MEAN, STD))
    features = []
    with torch.inference_mode(), ThreadPoolExecutor(6) as pool:
        text = model.encode_text(tok(prompts).cuda(), normalize=True)
        text = F.normalize(text.view(11,len(PROMPTS),-1).mean(1),dim=1)
        def submit(i):
            return [pool.submit(get, r, frozen["records"]) for r in rows[i:i+batch]]
        next_batch = submit(0)
        for i in range(0, len(rows), batch):
            jobs, next_batch = next_batch, submit(i+batch)
            pics,masks,meta = zip(*(f.result() for f in jobs))
            x = torch.from_numpy(np.concatenate(pics)).cuda().permute(0,3,1,2).float().div_(255)
            x = (x-mean)/std
            m = torch.from_numpy(np.concatenate(masks)).cuda()[:,None]
            v = torch.stack((x,x*(~m),x*m),1).flatten(0,1)
            v = F.interpolate(v,size=(224,224),mode="bicubic",align_corners=False,antialias=True)
            sims = (model.encode_image(v,normalize=True)@text.T).view(len(meta),11,3,11).cpu().numpy()
            require(np.isfinite(sims).all() and sims.dtype==np.float32, "View scores")
            features.extend(dict(**d,sim=s) for d,s in zip(meta,sims))
            print("views", len(features),flush=True)
    values = {k:np.stack([d[k] for d in features]) for k in features[0]}
    with VIEW.open("xb") as f:
        np.savez_compressed(f,**values,weights=digest(weights),code=digest(Path(__file__)),
                            clip=digest(Path(__file__).with_name("round18_clip_extract.py")),
                            checkpoint=CHECKPOINT,prompts=prompts,open_clip=open_clip.__version__)
    save(DEST/"frozen.json",dict(views=digest(VIEW),predictions=digest(OUT/"frozen.json")))


def readgt():
    require(read(DEST/"frozen.json")==dict(views=digest(VIEW),predictions=digest(OUT/"frozen.json")),
            "Inputs not frozen")
    with np.load(VIEW,allow_pickle=False) as src:
        d = dict(src)
    rows = manifest()
    require(d["ids"].tolist()==[r["key"] for r in rows] and d["code"].item()==digest(Path(__file__)),
            "Sample order or code")
    lut = np.full(256,-1,np.int64)
    lut[[11,12,17,4,5,8]] = [0,1,2,3,3,3]
    hist = []
    for i,r in enumerate(rows):
        f = ROOT.parent/"data/WildPASS/gtFine/val/cs"/(str(r["id"])+".png")
        require(digest(f)==r["gt"],"Wrong label")
        with Image.open(f) as im:
            raw = np.asarray(im)
        require(raw.dtype==np.uint8 and raw.shape==(400,2048)
                and np.isin(raw,[0,11,12,13,24,4,17,5,8]).all(), "Unknown label")
        y = np.load(OUT/(r["key"]+".npy"),allow_pickle=False)
        require(sha256(y.tobytes()).hexdigest()==d["pred_sha"][i],"Mask drift")
        t = lut[raw]
        use = t>=0
        hist.append(np.bincount(t[use]*13+y[use],minlength=52).reshape(4,13))
    with (DEST/"paired.npz").open("xb") as f:
        np.savez_compressed(f,**d,hist=np.stack(hist).astype(np.int64),
                            gt_sha=[r["gt"] for r in rows],views=digest(VIEW))
    print("PASS",len(hist),np.stack(hist).sum())


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step",choices=("extract","readgt"))
    ap.add_argument("--weights",type=Path)
    ap.add_argument("--batch",type=int,default=12)
    args=ap.parse_args()
    if args.step=="extract":
        if not args.weights:
            ap.error("--weights is required for extract")
        extract(args.weights,args.batch)
    else:
        readgt()
