"""Cross-check published export receipts, code fingerprints and the geometric budget."""
from pathlib import Path
import numpy as np
from round11_active import ROOT, digest, read, require
from round11_lite import plan, count
from round11_cyclic import layout


def verify():
    base=ROOT/"results/round11"
    p=read(base/"lite_probe_bf/probe.json")
    d=read(base/"lite_probe_bf/deployment.json")
    exp=d["compact_export"]
    q=read(base/"q8/metrics.json")
    m=read(base/"merge/export.json")
    k=exp["compact"]
    require(d["source"]=={name:digest(Path(__file__).with_name(name+".py"))
                          for name in ("round11_deploy","round11_lite","round11_q8")},
            "Export code changed")
    require(p["fp"]["parameters"]==p["reduced"]["parameters"]==k["before"]["parameters"]
            and p["fp"]["parameter_bytes"]==2*p["reduced"]["parameter_bytes"]
            and p["reduced"]["sha"]==exp["source_sha256"]==d["full"]["sha256"]
            and k["removed_parameters"]==k["before"]["parameters"]-k["after"]["parameters"]
            and k["file_bytes"]==q["storage"]["compact_bytes"]
            and k["sha256"]==d["compact"]["sha256"]==q["storage"]["source_sha256"]
            and d["q8"]["sha256"]==q["sha256"] and d["q8"]["verified"]
            and q["file_bytes"]<m["file_bytes"]<k["file_bytes"]<p["reduced"]["file_bytes"]<p["fp"]["file_bytes"],
            "Storage hierarchy")
    x,y=d["full"],d["compact"]
    require(all(x[key]==y[key] for key in ("arm","image_sha256","tokens","label_histogram",
                "png_sha256","reference_sha256","different_pixels")) and not x["different_pixels"]
            and x["arm"]=="bf10" and x["tokens"]==count(10) and sum(y["label_histogram"])==400*2048
            and x["architecture"]==k["before"] and y["architecture"]==k["after"],
            "Smoke-test receipt")
    for n in (8,10,12,14,18):
        starts=plan(n) if n!=14 else layout("index14")
        centers=(np.asarray(starts)+256)%2048
        distances=abs((np.arange(2048)[:,None]-centers+1024)%2048-1024).min(1)
        r=int(distances.max())
        require(n*(2*r-1)<2048<=n*(2*r+1) and len(set(starts))==n,
                "Coverage differs from lower bound")
        if n in (10,14):
            z=layout("index"+str(n))
            require(z[n//2:]==[(v+1024)%2048 for v in z[:n//2]] and set(z)==set(starts),
                    "Histories do not exchange")
    print("PASS file sizes, parameter counts, deployment receipts and discrete covering radii")


if __name__=="__main__":
    verify()
