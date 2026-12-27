"""Label-free frozen CLIP evidence, with and without the predicted region."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np
from PIL import Image
from round11_active import ROOT, read, require, digest, manifest

NAMES = ("road", "sidewalk", "building", "wall", "fence", "pole", "traffic light",
         "traffic sign", "vegetation", "terrain", "sky")
PROMPTS = ("a photo of a {}.", "a street scene with {}.", "a close-up photo of {}.")
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
VIS = ROOT/"runs/round16/visual"
SRC = ROOT/"runs/round12/streams"


def locate(y, width=400):
    """First most populated cyclic window per class, including the all-zero case."""
    cols = np.stack([(y == c).sum(0, dtype=np.int64) for c in range(11)])
    a = np.concatenate((cols, cols[:, :width-1]), axis=1)
    p = np.pad(a.cumsum(1), ((0, 0), (1, 0)))
    counts = p[:, width:] - p[:, :-width]
    start = counts.argmax(1)
    return start, counts[np.arange(11), start], cols.sum(1)


def evidence(image, y):
    start, n, area = locate(y)
    ix = (start[:, None] + np.arange(400)) % 2048
    pictures = image.transpose(1, 0, 2)[ix].transpose(0, 2, 1, 3)
    masks = y.T[ix].transpose(0, 2, 1) == np.arange(11)[:, None, None]
    require(np.array_equal(n, masks.sum((1, 2))), "Crop density mismatch")
    return pictures, masks, start, n, area


def source(mode):
    if mode == "index10":
        frozen = SRC/"frozen.json"
        refs = {r["key"]: r["sha"] for r in read(frozen)["records"]}
        rows = {r["image_id"]: r for r in read(ROOT/"runs/round5/dense/inputs.json")}
        with np.load(ROOT/"runs/round13/spatial/features.npz", allow_pickle=False) as z:
            ids = z["ids"].tolist()
            require(len(ids) == len(set(ids)) == 100 and z["streams"].item() == digest(frozen),
                    "Wrong source")
        return [(mode,k,rows[k]["path"],rows[k]["input_sha256"],refs[k]) for k in ids]
    frozen = read(VIS/"frozen.json")
    paths = {r["key"]: r["path"] for r in manifest(ROOT/"runs/round10")}
    protocol = read(VIS/"protocol.json")
    require(frozen["protocol"] == digest(VIS/"protocol.json") and protocol["arms"][0] == "d18",
            "Wrong D18 input")
    refs = {r["key"]: r["sha"][0] for r in frozen["records"]}
    return [(mode,r["key"],paths[r["key"]],r["rgb"],refs[r["key"]]) for r in protocol["rows"]]


def load(row):
    mode, k, path, rgb, ref = row
    require(digest(Path(path)) == rgb, "Wrong image")
    with Image.open(path) as im:
        image = np.asarray(im.convert("RGB"))
    if mode == "index10":
        f = SRC/(k+".npz")
        require(digest(f) == ref, "Wrong stream")
        with np.load(f, allow_pickle=False) as z:
            y = z["index10"].astype(np.float32).argmax(0).astype(np.uint8)
    else:
        y = np.load(VIS/"d18"/(k+".npy"), allow_pickle=False)
        require(sha256(y.tobytes()).hexdigest() == ref, "Wrong hard predictions")
    require(y.shape == (400,2048) and image.shape == (400,2048,3) and y.max()<13, "Shape")
    pics, masks, start, n, area = evidence(image, y)
    meta = dict(ids=k, area=area, n=n, start=start, rgb=rgb, pred_sha=sha256(y.tobytes()).hexdigest())
    if mode == "d18":
        from round19_i1_domain import geometry
        meta["geom"] = geometry(y)
    return pics, masks, meta


def run(mode, weights, batch):
    import open_clip
    import torch
    import torch.nn.functional as F
    rows = source(mode)
    out = ROOT/("runs/round18/i1_clip" if mode == "index10" else "runs/round19/i1_domain")
    require(not (out/"paired.npz").exists() and batch>0, "Frozen or invalid batch")
    model = open_clip.create_model("ViT-B-32", pretrained=str(weights), device="cuda").eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    prompts = [p.format(c) for c in NAMES for p in PROMPTS]
    mean, std = (torch.tensor(x,device="cuda").view(1,3,1,1) for x in (MEAN, STD))
    features = []
    with torch.inference_mode(), ThreadPoolExecutor(6) as pool:
        text = model.encode_text(tokenizer(prompts).cuda(), normalize=True)
        text = F.normalize(text.view(11,len(PROMPTS),-1).mean(1),dim=1)
        def submit(i):
            return [pool.submit(load, r) for r in rows[i:i+batch]]
        next_batch = submit(0)
        for i in range(0, len(rows), batch):
            jobs, next_batch = next_batch, submit(i+batch)
            pics, masks, meta = zip(*(f.result() for f in jobs))
            x = torch.from_numpy(np.concatenate(pics)).cuda().permute(0,3,1,2).float().div_(255)
            x = (x - mean)/std
            m = torch.from_numpy(np.concatenate(masks)).cuda()[:,None]
            v = torch.stack((x,x*(~m),x*m),1).flatten(0,1)
            v = F.interpolate(v, size=(224,224), mode="bicubic", align_corners=False, antialias=True)
            encoded = model.encode_image(v,normalize=True)
            sims = (encoded @ text.T).view(len(meta),11,3,11).cpu().numpy()
            require(np.isfinite(sims).all() and sims.dtype == np.float32, "Non-finite scores")
            features.extend(dict(**d,sim=s) for d,s in zip(meta,sims))
            print(mode, len(features), len(rows), flush=True)
    values = {k:np.stack([d[k] for d in features]) for k in features[0]}
    if mode == "index10":
        values["streams"] = digest(SRC/"frozen.json")
    out.mkdir(exist_ok=True,parents=True)
    with (out/"paired.npz").open("xb") as f:
        np.savez_compressed(f,**values,code=digest(Path(__file__)),weights=digest(weights),
                            prompts=prompts,open_clip=open_clip.__version__,torch_version=str(torch.__version__))
    print("PASS", values["sim"].shape, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("index10","d18"))
    ap.add_argument("--weights",type=Path,required=True)
    ap.add_argument("--batch",type=int,default=8)
    args = ap.parse_args()
    run(args.mode,args.weights,args.batch)
