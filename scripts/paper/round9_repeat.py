"""Preselect a different frame on each of the same 80 evaluation routes."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import defaultdict
import hashlib
from round9_views import ROOT, OUT as V, worker, sha, read, save

OUT = ROOT/"runs/round9/repeat"


def select():
    previous = read(V/"protocol.json")["rows"]
    routes = {r["route"] for r in previous if r["part"]=="syn"}
    excluded = {r["pixels"] for r in previous if r["part"]!="dense"}
    excluded.update(r["pixels"] for r in read(ROOT/"runs/study-transfer/inputs.json"))
    excluded.update(r["pixels"] for r in read(ROOT/"runs/round7/syn/inputs.json"))
    pool = defaultdict(list)
    for r in read(ROOT/"configs/piers/paper20261109/datasets/synpass_samples.json")["samples"]:
        src = r["source"]["path"]
        route = src.split("/")[-2]
        if route not in routes or r["canonical_pixel_sha256"] in excluded:
            continue
        pool[route].append(dict(source=src, pixels=r["canonical_pixel_sha256"],
            route=route, weather=src.split("/")[2], image_id=r["image_id"],
            source_sha256=r["source_sha256"], input_sha256=r["historical_canonical_png_sha256"],
            part="repeat"))
    rows = [min(pool[k],key=lambda r:hashlib.sha256(("PIERS/9R/"+r["source"]).encode()).digest())
            for k in sorted(routes)]
    if len(rows)!=80 or len({r["pixels"] for r in rows})!=80:
        raise ValueError("Expected a second, disjoint frame at each route")
    return rows


if __name__=="__main__":
    rows = select()
    OUT.mkdir(exist_ok=False)
    (OUT/"images").mkdir()
    save(OUT/"protocol.json",dict(rows=rows,code=sha(Path(__file__)),worker=sha(V.parents[2]/"scripts/paper/round9_views.py"),
         model=sha(OUT.parent/"fusion/model.json"),design="One extra frame on each test route. "
         "Frozen switch and learned convex gate vs old, cosine, center and no extra view. "
         "High TV defined within frame set, upper 40 by base direction disagreement over +/-128 columns. "
         "Further supervised study: matched base, center, equal, pair input heads, trained on 86 fit routes only. "
         "Primary paired-vs-equal in full 128 band. No claim of new sites."))
    with ProcessPoolExecutor(max_workers=8) as pool:
        records = sum(pool.map(worker,[(rows[i::8], OUT) for i in range(8)]),[])
    save(OUT/"complete.json",dict(records=records,protocol=sha(OUT/"protocol.json")))
