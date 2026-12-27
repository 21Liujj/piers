"""Rotate the ERP origin by half a turn. Same pixels, budget, and labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from PIL import Image
from round9_i2_rope import (ROOT, OUT as INDEXED, DENSE, SYN, TOKENS, SemanticEngine,
                            PositionProbe, rows_for, np, read, save, sha)

OUT = ROOT/"runs/round10/yaw"
ARMS = ("original","indexed","yaw","yaw_indexed")


class YawProbe(PositionProbe):
    def rotate(self, layer, original, xq, xk, freqs_cis, repeat_freqs_k=False):
        if self.indexed:
            return super().rotate(layer,original,xq,xk,freqs_cis,repeat_freqs_k)
        if self.active is None or not repeat_freqs_k or layer != len(self.layers[-1]):
            raise ValueError("Missing memory dispatch")
        self.layers[-1].append(layer)
        return original(xq,xk,freqs_cis,repeat_freqs_k=True)


def worker(rows):
    engine = SemanticEngine(ROOT,"i2",0,dict(mode="class_aware"))
    probe = YawProbe(engine)
    records = []
    for i,row in enumerate(rows):
        key = row["key"]
        path = Path(row["path"])
        if sha(path)!=row["rgb"] or engine.checkpoint_sha256!=row["checkpoint"]:
            raise ValueError("Changed RGB or checkpoint")
        with Image.open(path) as im:
            arr = np.asarray(im.convert("RGB"))
        if arr.shape!=(400,2048,3):
            raise ValueError(arr.shape)
        rotated = OUT/(key+".png")
        Image.fromarray(np.roll(arr,1024,axis=1)).save(rotated)
        masks = {}
        for indexed in (False,True):
            probe.indexed = indexed
            probe.begin_image(indexed and i==0)
            p,_,r = engine.predict(rotated,project_on_device=True)
            _,audit = probe.audit(r)
            if p.shape!=(13,400,2048) or not np.isfinite(p).all():
                raise ValueError("Invalid output")
            masks[ARMS[2+int(indexed)]] = np.roll(p.argmax(0).astype(np.uint8),-1024,axis=1)
        dest = OUT/(key+".npz")
        with dest.open("xb") as f:
            np.savez_compressed(f,**masks)
        records.append(dict(key=key,sha=sha(dest),rgb=sha(rotated),checks=audit["dense_checks"]))
        if i%5==0:
            print("paired",key,i+1,len(rows),flush=True)
    return records


def infer(n):
    rows = rows_for("syn")+rows_for("dense")
    if rows!=read(INDEXED/"protocol.json")["rows"]:
        raise ValueError("Cohort changed")
    OUT.mkdir(parents=True,exist_ok=False)
    save(OUT/"protocol.json",dict(code=sha(Path(__file__)),rows=rows,workers=n,roll=1024,
        tokens=TOKENS,arms=ARMS,bootstrap=10000,seed=1234,prior=sha(INDEXED/"frozen.json"),
        primary="Whole-image yaw_indexed vs yaw on each historical dataset. Both shifted +1024.",
        secondary="Original and relocated seam region (128 columns per side), yaw sensitivity, "
                  "fraction of class predictions changed on 400x2048, no new independent scenes."))
    with ProcessPoolExecutor(max_workers=n) as pool:
        records=sum(pool.map(worker,[rows[i::n] for i in range(n)]),[])
    save(OUT/"frozen.json",dict(protocol=sha(OUT/"protocol.json"),records=records))
    print("Frozen",len(records),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=8)
    infer(parser.parse_args().workers)
