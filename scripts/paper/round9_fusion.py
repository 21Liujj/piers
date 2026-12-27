"""One-view reliability learning and fusion, with explicit separation of fit, predict and score."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import hashlib
import numpy as np
from PIL import Image
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
V = ROOT / "runs/round9/views"
OUT = ROOT / "runs/round9/fusion"
COLS = np.arange(-256,256) % 2048
DIST = np.abs(np.arange(-256,256)+.5)
TAPER = np.cos((np.pi/2) * DIST / 256)**2
ARMS = ("base","legacy","equal","center","cosine","constant","geometry","learned","switch")
PRIMARY = "learned"
FIELDS = ("center_cos2","signed_side","base_entropy","new_entropy","entropy_gap",
          "peak_gap","base_margin","new_margin","probability_tv","base_direction_tv",
          "log_odds_contrast","edge_direction_tv","edge_entropy_gap")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    with path.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)


def manifest():
    header = read(V/"protocol.json")
    done = read(V/"complete.json")
    if sha(V/"protocol.json") != done["protocol"]:
        raise ValueError("Changed image manifest")
    by_key = {r["key"]:r for r in done["records"]}
    rows = []
    for r in header["rows"]:
        info = by_key[r["image_id"]]
        if info["calls"] != 19 or sum(info["tokens"]) != 10240:
            raise ValueError("Read or observation budget changed")
        rows.append(dict(**r,meta=info))
    if (len(by_key)!=266 or len(rows)!=266 or len({r["meta"]["ckpt"] for r in rows})!=1
        or len({r["route"] for r in rows if r["part"]!="dense"})!=166):
        raise ValueError("Not one frame per SynPASS location")
    return rows


def truth(rows, training):
    if any((r["part"]=="fit")!=training for r in rows):
        raise ValueError("Fit and test may not share labels")
    from round7_syn_score import scorer_index
    syn_rows = [r for r in rows if r["part"]!="dense"]
    idx, mapping, _ = scorer_index(syn_rows)
    labels = {}
    for row in syn_rows:
        k = row["image_id"]
        ref = idx[k]
        labels[k] = (ROOT.parent/"data"/ref["GT"]["path"],ref["GT_sha256"],mapping)
    if not training:
        from round6_joint import SCORER
        index = read(SCORER/"SCORER_ONLY_INDEX.json")
        for d in index["images"]:
            labels[d["image_id"]] = (Path(d["GT_path"]),d["GT_sha256"],index["map19_to13"])
    return labels


def label(ref):
    path,digest,mapping = ref
    if sha(path)!=digest:
        raise ValueError("Unpaired label")
    lut = np.full(256,255,np.uint8)
    lut[:len(mapping)] = mapping
    with Image.open(path) as im:
        return lut[np.array(im)]


def evidence(row):
    path = V/(row["image_id"]+".npz")
    if sha(path)!=row["meta"]["raw"]:
        raise ValueError("Raw views changed")
    with np.load(path) as f:
        data = dict(f)
    p,q = data["p"].astype("f"),data["q"].astype("f")
    if not np.array_equal(p.argmax(0),data["base"][:,COLS]):
        raise ValueError("Projection mismatch")
    p /= np.maximum(p.sum(0),1e-8)
    q /= np.maximum(q.sum(0),1e-8)
    return data,p,q


def features(p,q,tv):
    def describe(a):
        top = np.partition(a,-2,axis=0)[-2:]
        return -(a*np.log(a.clip(1e-8))).sum(0)/np.log(13),top[-1],top[-1]-top[0]
    hp,ap,mp = describe(p)
    hq,aq,mq = describe(q)
    edge = np.broadcast_to(TAPER,hp.shape)
    side = np.broadcast_to(np.sign(np.arange(-256,256)+.5),hp.shape)
    loggap = np.log((aq+.001)/(1.001-aq))-np.log((ap+.001)/(1.001-ap))
    return np.stack([edge,side,hp,hq,hp-hq,aq-ap,mp,mq,.5*np.abs(p-q).sum(0),
                     tv,loggap,edge*tv,edge*(hp-hq)],axis=-1).astype("f")


def example(job):
    row,ref = job
    d,p,q = evidence(row)
    x = features(p,q,d["tv"])
    y = label(ref)[:,COLS]
    # Uniform sampling of native valid pixels, with no balancing by class/outcome.
    rr,cc = np.where(y!=255)
    rng = np.random.default_rng(1234+int(row["image_id"][5:]))
    take = rng.choice(len(rr),min(len(rr),8192),replace=False)
    r,c = rr[take],cc[take]
    g = y[r,c]
    u = r*400//1024
    a,b = p.argmax(0)[u,c],q.argmax(0)[u,c]
    return x[u,c], p[g,u,c], q[g,u,c], (a!=b)&((a==g)|(b==g)), b==g


def solve(x,a,b,mode):
    # Minimize held-in mixture NLL or conditional binary switch log-loss.
    x = np.column_stack([np.ones(len(a)),x])
    def loss(v):
        score = x@v
        gate = expit(score)
        if mode=="switch":
            value = (np.logaddexp(0,score)-score*b).mean()
            residual = gate - b
        else:
            likelihood = (1-gate)*a + gate*b + 1e-8
            value = -np.log(likelihood).mean()
            residual = (a-b)*gate*(1-gate)/likelihood
        reg = .001
        grad = x.T@residual/len(a)
        grad[1:] += reg*v[1:]
        return value+reg/2*np.sum(v[1:]**2), grad
    opt = minimize(loss,np.zeros(x.shape[1]),method="L-BFGS-B",jac=True)
    if not opt.success:
        raise ValueError(opt.message)
    return dict(weights=opt.x.tolist(),sample_count=len(x),objective=float(opt.fun))


def fit(workers):
    rows = [r for r in manifest() if r["part"]=="fit"]
    if len(rows)!=86:
        raise ValueError("Wrong fitting cohort")
    OUT.mkdir(exist_ok=False)
    save(OUT/"design.json",dict(code=sha(Path(__file__)),source=sha(V/"complete.json"),
         fields=FIELDS,primary=PRIMARY,arms=ARMS,split=[r["route"] for r in rows],
         conditions=["full","seam128","core32","high_tv_seam128"],margin="TV top half at dataset level",
         train="86 SynPASS locations, 8192 valid native pixels per frame maximum. Supervised, not zero shot.",
         comparisons="Primary: learned-legacy and learned-cosine, 128 columns each side; other contrasts exploratory."))
    labels = truth(rows,True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        items = pool.map(example,[(r,labels[r["image_id"]]) for r in rows])
        x,a,b,ok,target = (np.concatenate(z) for z in zip(*items))
    mu,std = x.mean(0,dtype=float),x.std(0,dtype=float).clip(.005)
    x = (x-mu)/std
    models = {mode:solve(x[:,:n],a,b,mode) for mode,n in
              [("constant",0),("geometry",1),("learned",len(FIELDS))]}
    models["switch"] = solve(x[ok],a[ok],target[ok].astype(float),"switch")
    save(OUT/"model.json",dict(mu=mu.tolist(),std=std.tolist(),models=models,design=sha(OUT/"design.json")))
    print("frozen",models,flush=True)


def predict_one(job):
    r,m = job
    d,p,q = evidence(r)
    x = features(p,q,d["tv"])
    x = (x-np.array(m["mu"],"f"))/np.array(m["std"],"f")
    def blend(w):
        return ((1-w)*p+w*q).argmax(0).astype(np.uint8)
    masks = dict(base=d["base"][:,COLS],legacy=d["old"],equal=blend(.5),
                 center=q.argmax(0).astype(np.uint8),cosine=blend(TAPER.astype("f")[None]))
    for name,model in m["models"].items():
        w = np.array(model["weights"],"f")
        alpha = expit(w[0]+x[:,:,:len(w)-1] @ w[1:])
        masks[name] = (np.where(alpha>=.5,masks["center"],masks["base"])
                       if name=="switch" else blend(alpha))
    dest = OUT/(r["image_id"]+".npz")
    with dest.open("xb") as f:
        np.savez_compressed(f,**masks)
    return dict(key=r["image_id"],sha=sha(dest),part=r["part"],
                tv=float(d["tv"][:,128:384].mean(dtype=np.float64)))


def predict(workers):
    rows = [r for r in manifest() if r["part"]!="fit"]
    m = read(OUT/"model.json")
    design = read(OUT/"design.json")
    if (set(design["split"])&{r["route"] for r in rows} or m["design"]!=sha(OUT/"design.json")
            or design["code"]!=sha(Path(__file__)) or design["source"]!=sha(V/"complete.json")):
        raise ValueError("Data leakage or model mismatch")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(predict_one,[(r,m) for r in rows]))
    high = []
    for part in ["dense","syn"]:
        ordered = sorted([r for r in records if r["part"]==part],key=lambda r:(-r["tv"],r["key"]))
        high.extend(r["key"] for r in ordered[:len(ordered)//2])
    save(OUT/"frozen.json",dict(records=records,high=high,model=sha(OUT/"model.json")))
    print("predicted",len(records),flush=True)


def score_image(job):
    r,frozen,ref = job
    gt = label(ref)
    file = OUT/(r["image_id"]+".npz")
    if sha(file)!=frozen["sha"]:
        raise ValueError("Changed prediction")
    with np.load(file) as f:
        preds = dict(f)
    raw = V/(r["image_id"]+".npz")
    if sha(raw)!=r["meta"]["raw"]:
        raise ValueError("Changed reference")
    ix = np.arange(len(gt))*400//len(gt)
    with np.load(raw) as z:
        base = z["base"][ix]
    keep = gt!=255
    keep[:,COLS] = False
    def hist(y,p):
        return np.bincount(y.astype(int)*13+p,minlength=169)
    outside = hist(gt[keep],base[keep])
    y = gt[:,COLS]
    band = np.where(DIST<32,0,np.where(DIST<128,1,2))
    valid = y!=255
    offsets = (y.astype(np.int32)*13 + 169*band)[valid]
    scores = []
    for name in ARMS:
        pred = preds[name][ix]
        h = np.bincount(offsets+pred[valid],minlength=3*169).reshape(3,169)
        scores.append([h.sum(0)+outside,h[0]+h[1],h[0]])
    return np.array(scores)


def summarize(h):
    n = len(h)
    w = np.vstack([np.ones(n),np.random.default_rng(1234).multinomial(n,np.full(n,1/n),10000)])
    scores = {}
    for i,name in enumerate(ARMS):
        cm = (w@h[:,i]).reshape(-1,13,13)
        t = np.diagonal(cm,axis1=1,axis2=2)
        scores[name] = 100*(t/(cm.sum(1)+cm.sum(2)-t).clip(1)).mean(1)
    diffs = {}
    for name in ARMS:
        for ref in ("base","legacy","equal","cosine","center","geometry"):
            if name==ref:
                continue
            d = scores[name]-scores[ref]
            diffs[f"{name}-{ref}"] = [float(d[0]),*np.quantile(d[1:],[.025,.975]).tolist()]
    return dict(n=n,mIoU={k:float(v[0]) for k,v in scores.items()},delta=diffs)


def score(workers):
    rows = [r for r in manifest() if r["part"]!="fit"]
    labels = truth(rows,False)
    pred = read(OUT/"frozen.json")
    records = {r["key"]:r for r in pred["records"]}
    if pred["model"]!=sha(OUT/"model.json"):
        raise ValueError("Model changed")
    result = {}
    for name,n in (("dense",100),("syn",80)):
        items = [r for r in rows if r["part"]==name]
        ids = [r["image_id"] for r in items]
        high = np.isin(ids,pred["high"])
        if len(ids)!=n or high.sum()!=n//2:
            raise ValueError("Incomplete cohort")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            h = np.stack(list(pool.map(score_image,[(r,records[k],labels[k]) for k,r in zip(ids,items)])))
        np.savez_compressed(OUT/f"{name}_paired.npz",h=h,ids=ids,high=high,arms=ARMS)
        block = {key:summarize(h[:,:,j]) for j,key in enumerate(["full","seam128","core32"])}
        block["high_tv_seam128"] = summarize(h[high,:,1])
        result[name] = block
        print(name,block["seam128"]["mIoU"],flush=True)
    save(OUT/"metrics.json",result)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=["fit","predict","score"])
    p.add_argument("--workers",type=int,default=6)
    args = p.parse_args()
    {"fit":fit,"predict":predict,"score":score}[args.stage](args.workers)
