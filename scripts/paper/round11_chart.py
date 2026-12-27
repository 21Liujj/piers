"""Compact performance and paired quality figure from the R11 public archives."""
from math import ceil
from pathlib import Path
from round9_verify import arrays, interval, replay, weights
from round11_active import ROOT, read

BASE=ROOT/"results/round11"
ARMS=["fp18","fp10","bf18","bf12","bf10","bf8","fold_bf10","merge_bf10","q8_bf10","index10","index14"]
LABEL=["FP32 / 18","FP32 / 10","BF16 / 18","BF16 / 12","BF16 / 10","BF16 / 8",
       "Fold / 10","Merged / 10","Q8 file / 10","C2 + pos / 10","C2 + pos / 14"]
PARTS=["syn","replica","dense"]
NAMES=["SynPASS 80","SynPASS 86","DensePASS 100"]


def effects(k):
    l=arrays(BASE/"lite"/(k+"_paired.npz"))
    f=arrays(BASE/"fold"/(k+"_paired.npz"))
    t=arrays(BASE/"q8"/(k+"_paired.npz"))
    g=arrays(BASE/"merge"/(k+"_paired.npz"))
    c=arrays(BASE/"cyclic"/(k+"_paired.npz"))
    for x in (f,t,g,c):
        if x["ids"].tolist()!=l["ids"].tolist():
            raise ValueError("Mismatched order")
    import numpy as np
    h=np.stack([x["hist"][:,x["arms"].tolist().index(a),0] for a,x in
                zip(ARMS[:7],[l]*6+[f])]+[g["hist"][:,0,0],t["hist"][:,0,0]]+
               [c["hist"][:,c["arms"].tolist().index(a),0] for a in ARMS[-2:]],axis=1)
    v=replay(h,ARMS,weights(len(h)))
    return [interval(v[a]-v["fp18"]) for a in ARMS]


def draw():
    d=[effects(k) for k in PARTS]
    a=read(BASE/"speed/metrics.json")["arms"]
    domain=max(1,ceil(max(abs(y) for data in d for row in data for y in row)*2)/2)
    max_ms=max(a[k]["mean_ms"] for k in ARMS)
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1230" height="726" viewBox="0 0 1230 726">',
         '<rect width="1230" height="726" fill="#f8fafc"/>',
         '<g font-family="Arial, sans-serif" fill="#152d49">']
    def text(x,y,t,size=16,anchor="start",color="#152d49",bold=False):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                   f'fill="{color}" font-weight="{700 if bold else 400}">{t}</text>')
    def line(x,y,w,h,c,s=1):
        out.append(f'<line x1="{x:.2f}" x2="{w:.2f}" y1="{y}" y2="{h}" stroke="{c}" stroke-width="{s}"/>')
    text(28,41,"Panorama segmentation   /   Cost and quality on the same model",25,bold=True)
    text(28,71,"A800     •     Batch 1     •     2048 × 400     •     Semantic branch only",17,color="#53677d")
    text(28,119,"Mode / views",16,bold=True)
    text(212,119,"Mean time (ms)",16,bold=True)
    text(422,119,"Speedup",16,"middle",bold=True)
    line(25,132,1205,132,"#b9c5d1")
    for j in range(len(ARMS)):
        y=167+45*j
        if j in (4,9):
            out.append(f'<rect x="17" y="{y-22}" width="1190" height="44" fill="#d9f1ed"/>')
        k=ARMS[j]
        text(28,y+5,LABEL[j],16,bold=j==4)
        t=a[k]["mean_ms"]
        text(196,y+5,f"{t:.1f}",15,"end")
        line(210,y,210+150*t/max_ms,y,"#10796d" if j==4 else "#557ea6",10)
        text(422,y+5,f'{a["fp18"]["mean_ms"]/t:.2f}×',16,"middle",bold=j==4)
    for i,part in enumerate(d):
        x=582+243*i
        text(x,105,NAMES[i],17,"middle",bold=True)
        for dx,label in [(-92,f"−{domain:g}"),(0,"0"),(92,f"+{domain:g}")]:
            text(x+dx,125,label,13,"middle","#647b91")
            line(x+dx,134,x+dx,640,"#9fb2c6" if not dx else "#e0e6ed")
        for j,(mu,lo,hi) in enumerate(part):
            y=162+45*j
            c="#087665" if lo>0 else "#b44733" if hi<0 else "#355879"
            scale=92/domain
            line(x+lo*scale,y,x+hi*scale,y,c,2)
            for v in (lo,hi):
                line(x+v*scale,y-4,x+v*scale,y+4,c,1.5)
            out.append(f'<circle cx="{x+mu*scale:.2f}" cy="{y}" r="4" fill="{c}"/>')
            text(x,y+18,f"{mu:+.2f}" if j else "reference",14,"middle",c,j==4)
    line(25,643,1205,643,"#b9c5d1")
    text(28,675,"Points show full-image mIoU change in percentage points against FP32 / 18. Bars show paired 95% bootstrap intervals.",16)
    text(28,701,"Time includes file read through CPU output. Both C2 variants use Q8 storage, BF16 inference and indexed memory.",15,color="#53677d")
    out+=["</g>","</svg>"]
    return "\n".join(out)+"\n"


if __name__=="__main__":
    (ROOT/"docs/research/round11_gpu.svg").write_text(draw(),encoding="utf8",newline="\n")
