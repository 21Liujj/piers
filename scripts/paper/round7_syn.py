"""Select a GT-free SynPASS cohort first, then replay the unchanged Round 6 factorial."""
import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/"runs/round4/transfer/inputs.json"
R6 = Path(__file__).with_name("round6_vision.py")
SEED = 1234
WEATHER = ("cloud","fog","rain","sun")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path,obj):
    with path.open("x") as f:
        json.dump(obj,f,indent=2,allow_nan=False)


def rank(key):
    return sha256(f"{SEED}/{key}".encode()).hexdigest()


def select(rows):
    """Round-robin locations by weather. Each location contributes exactly two frames."""
    groups = defaultdict(lambda:defaultdict(list))
    fields = ("image_id","source","source_sha256","pixels","route","weather","input_sha256")
    for r in rows:
        row = {k:r[k] for k in fields}
        src = Path(row["source"])
        if (src.is_absolute() or ".." in src.parts or src.parts[:2]!=("SynPASS","img")
                or src.parts[2]!=row["weather"] or src.parts[-2]!=row["route"]
                or row["weather"] not in WEATHER or not re.fullmatch(r"image[0-9]+",row["image_id"])):
            raise ValueError("Unexpected image-only source record")
        groups[row["route"]][row["weather"]].append(row)
    if (len(groups)!=86 or len(rows)!=860 or len(set(r["pixels"] for r in rows))!=len(rows)
            or len(set(r["image_id"] for r in rows))!=len(rows)):
        raise ValueError("Expected the complete Round 4 transfer pool")
    buckets = defaultdict(deque)
    for route in sorted(groups,key=rank):
        options = groups[route]
        primary = min(options,key=lambda w:(len(buckets[w]),WEATHER.index(w)))
        buckets[primary].append(route)
    selected = []
    used = Counter()
    while any(buckets.values()):
        for weather in WEATHER:
            if not buckets[weather]:
                continue
            route = buckets[weather].popleft()
            views = groups[route]
            if len(views)>1:
                other = min((w for w in views if w!=weather),key=lambda w:(used[w],WEATHER.index(w)))
                pair = [min(views[w],key=lambda r:rank(r["source"])) for w in (weather,other)]
            else:
                seq = sorted(views[weather],key=lambda r:r["source"])
                half = len(seq)//2
                if not half:
                    raise ValueError(f"Fewer than two source frames: {route}")
                start = int(rank(route)[:16],16)%half
                pair = [seq[start],seq[start+len(seq)-half]]
            used.update(r["weather"] for r in pair)
            selected.extend(pair)
    if len(selected)!=172 or set(Counter(r["route"] for r in selected).values())!={2}:
        raise ValueError("Location sampling failed")
    return selected


def manifest(args):
    rows = read(args.inputs)
    picked = select(rows)
    args.out.mkdir(parents=True,exist_ok=False)
    save(args.out/"inputs.json",picked)
    record = dict(pool=digest(args.inputs),inputs=digest(args.out/"inputs.json"),
                  script=digest(Path(__file__)),worker=digest(R6),seed=SEED,
                  selection="Round-robin routes by weather, preferring two distinct weather conditions. "
                  "For a single weather, SHA256(seed/route) picks a source index in the first half "
                  "and the second frame is half a sequence later.",
                  pool_images=len(rows),locations=86,images=len(picked),
                  weather=dict(Counter(r["weather"] for r in picked)),
                  cross_weather_locations=sum(a["weather"]!=b["weather"] for a,b in zip(picked[::2],picked[1::2])))
    save(args.out/"frozen.json",record)
    print(json.dumps(record,indent=2),flush=True)


def canonical(job):
    from PIL import Image
    row,folder = job
    source = ROOT.parent/"data"/row["source"]
    if digest(source)!=row["source_sha256"]:
        raise ValueError(f"Raw image SHA mismatch: {source}")
    with Image.open(source) as im:
        if im.size!=(2048,1024):
            raise ValueError("Unexpected SynPASS geometry")
        image = im.convert("RGB").resize((2048,400),Image.Resampling.BICUBIC)
    if sha256(image.tobytes()).hexdigest()!=row["pixels"]:
        raise ValueError(f"Canonical pixel mismatch: {source}")
    path = folder/(row["image_id"]+".png")
    with path.open("xb") as f:
        image.save(f,format="PNG")
    with Image.open(path) as im:
        if sha256(im.convert("RGB").tobytes()).hexdigest()!=row["pixels"]:
            raise ValueError("PNG roundtrip mismatch")
    return dict(row,path=str(path),historical_input_sha256=row["input_sha256"],input_sha256=digest(path))


def infer(args):
    from round6_vision import worker,POLICIES,STARTS
    folder = args.manifest.resolve()
    frozen = read(folder/"frozen.json")
    if (frozen["script"]!=digest(Path(__file__)) or frozen["worker"]!=digest(R6)
            or frozen["inputs"]!=digest(folder/"inputs.json") or frozen["pool"]!=digest(args.inputs)):
        raise ValueError("Source cohort or frozen code changed")
    picked = read(folder/"inputs.json")
    if picked!=select(read(args.inputs)):
        raise ValueError("Manifest selection was not reproducible")
    if not 0<=args.limit<=len(picked) or args.workers<1:
        raise ValueError("Invalid worker count or limit")
    rows = picked[:args.limit] if args.limit else picked
    root = args.out.resolve()
    root.mkdir(parents=True,exist_ok=False)
    images = root/"images"
    images.mkdir()
    with ProcessPoolExecutor(max_workers=min(8,len(rows),args.workers)) as pool:
        canonical_rows = list(pool.map(canonical,[(r,images) for r in rows]))
    save(root/"inputs.json",canonical_rows)
    save(root/"frozen.json",frozen)
    for policy in POLICIES:
        (root/policy).mkdir()
    jobs = [(p,r) for r in canonical_rows for p in POLICIES]
    n = min(args.workers,len(jobs))
    save(root/"protocol.json",dict(dataset="synpass13",code=digest(R6),runner=digest(Path(__file__)),
         inputs=digest(root/"inputs.json"),manifest=digest(root/"frozen.json"),
         engine=digest(ROOT/"scripts/piers/full_model_semantic.py"),
         ids=[r["image_id"] for r in canonical_rows],hashes=[r["input_sha256"] for r in canonical_rows],
         routes=[r["route"] for r in canonical_rows],weather=[r["weather"] for r in canonical_rows],
         workers=n,limit=args.limit,policies=POLICIES,starts=STARTS,seam_each_side=128,
         primary=["medoid/base - reuse/base","joint - center","joint - uniform expectation"],
         uniform="mean confusion over five equally probable choices",bootstrap_unit="route"))
    print("Canonical RGB verified",len(rows),"frames",len(jobs),"sequences",flush=True)
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=n) as pool:
        total = sum(pool.map(worker,[(jobs[j::n],root) for j in range(n)]))
    if total!=len(jobs):
        raise ValueError("Incomplete prediction cohort")
    save(root/"complete.json",dict(sequences=total,wall_s=time.monotonic()-start,
                                   protocol=digest(root/"protocol.json")))
    print("DONE",total,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["manifest","infer"])
    p.add_argument("--inputs",type=Path,default=SOURCE)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=ROOT/"runs/round7/syn_manifest")
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--limit",type=int,default=0)
    args = p.parse_args()
    (manifest if args.command=="manifest" else infer)(args)
