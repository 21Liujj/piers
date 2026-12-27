"""Post-hoc audit of coincident errors, isolated from estimation of the gate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import numpy as np
from round11_active import ROOT, digest, require, read
from round11_lite import save

CFG = ROOT/"configs/piers/paper20261109"
OUT = ROOT/"runs/round16/i1_audit"
DATA = ROOT/"results/round16"
NAME = "densepass_samples.json"


def inputs():
    records = read(CFG/"datasets"/NAME)["samples"]
    return {r["image_id"]:r for r in records},read(CFG/"tasks.json")["densepass13"]["map"]


def block(task):
    k,rec,mapping,stream_sha,txt_sha = task
    from PIL import Image
    from round12_joint_extract import CACHE,STREAMS
    path = STREAMS/(k+".npz")
    require(digest(path)==stream_sha,"Frozen semantic stream")
    with np.load(path,allow_pickle=False) as z:
        pred=z["index10"].argmax(0)
    with np.load(CACHE/"evidence/dense"/(k+".npz"),allow_pickle=False) as z:
        bits=z["independent"]
    require(sha256(bits.tobytes()).hexdigest()==txt_sha,"Different masks")
    text=np.unpackbits(bits,axis=2).astype(bool)
    raw=(ROOT.parent/"data"/rec["GT"]["path"]).read_bytes()
    require(sha256(raw).hexdigest()==rec["GT_sha256"],"GT changed")
    with Image.open(BytesIO(raw)) as im:
        gt=np.asarray(im)
    lut=np.full(256,13,np.uint8)
    lut[:len(mapping)]=np.minimum(mapping,13)
    require(gt.shape==pred.shape==(400,2048) and gt.dtype==np.uint8,"Grid")
    y=lut[gt]
    def hist(m):
        return np.bincount(y[m],minlength=14)
    return np.stack([[hist(pred==c),hist(t),hist((pred==c)&t)] for c,t in enumerate(text)])


def extract():
    from round12_joint_extract import STREAMS
    cfg,mapping=inputs()
    ref={r["key"]:r["sha"] for r in read(STREAMS/"frozen.json")["records"]}
    parent=OUT.parent/"i1_yaw/paired.npz"
    with np.load(parent,allow_pickle=False) as z:
        ids=z["ids"].tolist()
        tasks=[(k,cfg[k],mapping,ref[k],txt) for k,txt in zip(ids,z["hashes"])]
    with ProcessPoolExecutor(3) as pool:
        h=np.stack(list(pool.map(block,tasks)))
    OUT.mkdir(exist_ok=False,parents=True)
    with (OUT/"paired.npz").open("xb") as f:
        np.savez_compressed(f,ids=ids,hist=h,gt_sha=[cfg[k]["GT_sha256"] for k in ids],
                            code=digest(Path(__file__)),inputs=digest(parent))
    print("PASS",h.shape,flush=True)


def summarize():
    cfg,_=inputs()
    root=DATA/"i1_yaw"
    ref=read(root/"metrics.json")
    prior=DATA.parent/"round12/joint/counts.npz"
    target=DATA/"i1_audit/paired.npz"
    with np.load(target,allow_pickle=False) as f, np.load(root/"paired.npz",allow_pickle=False) as z, \
            np.load(prior,allow_pickle=False) as y:
        ids=f["ids"].tolist()
        require(ids==z["ids"].tolist()==y["ids"].tolist() and
                f["code"].item()==digest(Path(__file__)) and
                f["gt_sha"].tolist()==[cfg[k]["GT_sha256"] for k in ids] and
                f["inputs"].item()==ref["paired"]==digest(root/"paired.npz"),"Metadata")
        pred,text,both=f["hist"].transpose(2,0,1,3)
        j=y["routes"].tolist().index("index10")
        native=y["native"].reshape(3,100,13,13)[j]
        require(np.array_equal(pred[:,:,:13],native.transpose(0,2,1)[:,:11])
                and np.array_equal(pred.sum(2),z["area"]) and np.array_equal(text.sum(2),z["text_area"])
                and np.array_equal(both.sum(2),z["overlap"][:,:,0]) and (both<=pred).all()
                and (both<=text).all() and both.min()>=0,"Component mismatch")
        rank=(z["overlap"]>=z["overlap"][:,:,:1]).sum(2)
    alarm=np.unpackbits(np.frombuffer(bytes.fromhex(ref["alarms_hex"]),dtype=np.uint8)).reshape(ref["gates_shape"]).astype(bool)
    absent=native.sum(2)[:,:11]==0
    base=alarm[0,0]
    persistent=alarm[:,0].all(0)
    unique=absent&(rank==1)
    require(absent.sum()==231 and base.sum()==25 and persistent.sum()==13 and unique.sum()==7
            and np.all(~alarm|absent),"Query support")
    def entries(mask):
        records=[]
        for i,c in zip(*np.where(mask)):
            h=both[i,c]
            records.append(dict(key=ids[i],query=ref["classes"][c],base=bool(base[i,c]),
              persistent=bool(persistent[i,c]),yaw=bool(alarm[0,1,i,c]),rank=int(rank[i,c]),
              valid=int(h[:13].sum()),ignored=int(h[13]),dominant=int(h[:13].argmax()) if h[:13].sum() else None,
              dominant_pixels=int(h[:13].max()),semantic_valid=int(pred[i,c,:13].sum())))
        return records
    return dict(paired=digest(target),gates=digest(root/"metrics.json"),
                unique=entries(unique),persistent=entries(persistent),base=entries(base))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["extract","score","verify"])
    mode=p.parse_args().mode
    if mode=="extract":
        extract()
    else:
        path=DATA/"i1_audit/metrics.json"
        result=summarize()
        if mode=="score":
            save(path,result)
        else:
            require(result==read(path),"Changed attribution")
        print("PASS",len(result["unique"]),len(result["persistent"]))
