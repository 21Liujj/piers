"""Label-blind semantic confidence and latitude-conditioned text support on R12."""
from hashlib import sha256
from round12_joint_extract import ROOT, CACHE, STREAMS, C, ROUTES, np, check, read, digest, Path

DEST=ROOT/"runs/round13/spatial"
SEM=["average_confidence","average_margin","peak_confidence","confident_fraction",
     "log_confident_area","log_soft_area","vertical_mean","vertical_sd","max_tile_fraction"]
TEXT=["log_text_area","text_present","log_overlap","text_recall","semantic_recall",
      "dice","conditional_covariance","conditional_correlation","posterior_inside_text"]


def summarise(prob,external,torch):
    # All spatial summaries use predicted class probabilities and masks only.
    p=torch.from_numpy(prob).cuda().float()
    vals=p.topk(2,dim=0).values
    mask=(p.argmax(0)[None]==torch.arange(C,device=p.device)[:,None,None]).float()
    q=p[:C]
    n=mask.sum((1,2))
    den=n.clamp_min(1)
    peak=(mask*q).amax((1,2))
    strong=(mask*(q>=.75)).sum((1,2))
    tiles=mask.view(C,8,50,32,64).sum((2,4))
    y=(torch.arange(400,device=p.device)+.5)/400
    rows=mask.sum(2)
    center=(rows*y).sum(1)/den
    dev=((rows*y.square()).sum(1)/den-center.square()).clamp_min(0).sqrt()
    F=[(mask*q).sum((1,2))/den,(mask*(vals[0]-vals[1])).sum((1,2))/den,
       peak,strong/den,strong.log1p(),q.sum((1,2)).log1p(),center,dev,tiles.amax((1,2))/den]
    t=torch.from_numpy(external).cuda().float()
    b=t.sum((1,2))
    expected=(rows*t.sum(2)).sum(1)/2048
    var1=(n-rows.square().sum(1)/2048).clamp_min(0)
    var2=(b-t.sum(2).square().sum(1)/2048).clamp_min(0)
    for shift in (0,1024):
        z=t.roll(shift,2)
        u=(mask*z).sum((1,2))
        F.extend([b.log1p(),(b>0).float(),u.log1p(),u/b.clamp_min(1),u/den,
                  2*u/(n+b).clamp_min(1),(u-expected)/den,
                  (u-expected)/(var1*var2).sqrt().clamp_min(1),
                  (q*z).sum((1,2))/b.clamp_min(1)])
    return n.cpu().numpy().astype(np.int64),torch.stack(F,1).cpu().numpy()


def run():
    import torch
    frozen=read(STREAMS/"frozen.json")
    rec={r["key"]:r for r in frozen["records"]}
    with np.load(ROOT/"runs/round12/joint/counts.npz",allow_pickle=False) as index:
        order=index["ids"].tolist()
    check(len(order)==len(rec)==100 and set(order)==set(rec),"Input identity")
    hashes,features,areas=[],[],[]
    for i,k in enumerate(order):
        with np.load(CACHE/"evidence/dense"/(k+".npz"),allow_pickle=False) as f:
            bits=f["independent"]
        hashes.append(sha256(bits.tobytes()).hexdigest())
        text=np.unpackbits(bits,axis=2)
        check(text.shape==(11,400,2048),"External mask shape")
        path=STREAMS/(k+".npz")
        check(digest(path)==rec[k]["sha"],"Stream drift")
        with np.load(path,allow_pickle=False) as f:
            a,x=zip(*(summarise(f[r],text,torch) for r in ROUTES))
        areas.append(a)
        features.append(x)
        if i%10==0:
            print("Label-blind features",i+1,flush=True)
    DEST.mkdir(exist_ok=False,parents=True)
    with (DEST/"features.npz").open("xb") as out:
        np.savez_compressed(out,ids=np.array(order),features=np.stack(features,1),area=np.stack(areas,1),
             hashes=np.array(hashes),streams=digest(STREAMS/"frozen.json"),code=digest(Path(__file__)))
    print("Exported 300 stream summaries",flush=True)


if __name__=="__main__":
    run()
