"""Apply the frozen R10 sampling design to the other 86 SynPASS sites."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import round10_ring as ring

R9=ring.ROOT/"runs/round9/views"
OUT=ring.OUT.parent/"replica"


def worker(rows):
    ring.OUT=OUT
    return ring.worker(rows)


def infer(n):
    from round7_syn import read
    previous=read(ring.OUT/"protocol.json")
    if (previous["code"]!=ring.sha(Path(ring.__file__))
            or previous["geometry"]!={k:ring.describe(v) for k,v in ring.PLANS.items()}):
        raise ValueError("Sampling implementation changed")
    old={r["group"] for r in previous["rows"] if r["profile"]=="syn"}
    records={r["key"]:r for r in read(R9/"complete.json")["records"]}
    rows=[]
    for r in read(R9/"protocol.json")["rows"]:
        if r["part"]!="fit":
            continue
        k=r["image_id"]
        m=records[k]
        if r["input_sha256"]!=m["rgb"]:
            raise ValueError(k)
        rows.append(dict(group=r["route"],key=k,rgb=m["rgb"],checkpoint=m["ckpt"],
                         path=str(R9/"images"/(k+".png"))))
    sites={r["group"] for r in rows}
    if len(rows)!=86 or len(sites)!=86 or sites & old:
        raise ValueError("Overlapping sites")
    OUT.mkdir(exist_ok=False)
    ring.save(OUT/"protocol.json",dict(rows=rows,workers=n,code=ring.sha(Path(__file__)),
        seed=1234,bootstrap=10000,design=ring.sha(ring.OUT/"protocol.json"),
        primary="ring_taper vs line_taper, seam128 and full on 86 different locations",
        note="R9 fit cohort, used before for supervised fusion, no fitted parameters in these samplers."))
    with ProcessPoolExecutor(max_workers=n) as pool:
        rec=sum(pool.map(worker,[rows[j::n] for j in range(n)]),[])
    ring.save(OUT/"frozen.json",dict(protocol=ring.sha(OUT/"protocol.json"),records=rec))
    print("Frozen",len(rec))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=8)
    infer(p.parse_args().workers)
