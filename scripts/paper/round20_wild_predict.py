"""Frozen d18 predictions on the 400 RGB-deduplicated WildPASS panoramas, for I1."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np
from PIL import Image
from round13_wild import RGB, manifest, ROOT, digest, require, save
from round16_visual import Outdoor, CHECKPOINT

OUT = ROOT/"runs/round20/d18"


def shard(rows):
    engine = Outdoor("d18")
    predictions = []
    for j, r in enumerate(rows):
        path = RGB/(str(r["id"])+".png")
        require(digest(path) == r["rgb"], "Image digest")
        with Image.open(path) as image:
            require(sha256(image.convert("RGB").tobytes()).hexdigest()==r["pixels"], "RGB digest")
        y = engine.predict(path)
        with (OUT/(r["key"]+".npy")).open("xb") as f:
            np.save(f,y,allow_pickle=False)
        predictions.append((r["key"],sha256(y.tobytes()).hexdigest()))
        if not j%8:
            print(rows[0]["key"], j+1, len(rows), flush=True)
    return predictions


def main(n):
    rows = [{k:r[k] for k in ("key","id","rgb","pixels")} for r in manifest()]
    require(1<=n<=16 and len(rows)==400, "Cohort or workers")
    OUT.mkdir(parents=True,exist_ok=False)
    save(OUT/"protocol.json", dict(rows=rows, code=digest(Path(__file__)), checkpoint=CHECKPOINT,
         d18=digest(Path(__file__).with_name("round16_visual.py")), workers=n, text=False))
    with ProcessPoolExecutor(n) as pool:
        records = dict(sum(pool.map(shard, [rows[i::n] for i in range(n)]),[]))
    require(set(records)=={r["key"] for r in rows}, "Incomplete predictions")
    save(OUT/"frozen.json", dict(records=records, protocol=digest(OUT/"protocol.json")))
    print("PASS",len(records),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=8)
    main(p.parse_args().workers)
