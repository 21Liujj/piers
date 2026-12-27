"""Render matched SPAN8 calibration and A800 timing comparisons as a portable SVG."""
from html import escape
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"results/round13"
OUT=ROOT/"docs/research/round13_indoor.svg"


def render():
    acc=json.loads((DATA/"transfer/metrics.json").read_bytes())["mIoU"]
    perf=json.loads((DATA/"fast/metrics.json").read_bytes())
    colors=["#677487","#087873","#3c559a"]
    ink="#182f43"
    gray="#50627a"
    parts=['<svg viewBox="0 0 1060 586" width="1060" height="586" xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title desc">',
           '<title id="title">SPAN8 indoor semantic segmentation</title>',
           '<desc id="desc">Matched output calibration improves 12-window mIoU. Timing includes calibration and excludes text.</desc>',
           '<rect width="1060" height="586" fill="#f8fafb"/>',
           '<g font-family="Inter, Segoe UI, Arial, sans-serif" fill="#182f43">']
    def label(x,y,text,size=16,color=ink,weight=400,anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(text)}</text>')
    def line(x,y,z,w,color,width):
        parts.append(f'<line x1="{x:.2f}" y1="{y}" x2="{z:.2f}" y2="{w}" stroke="{color}" stroke-width="{width}"/>')
    label(38,41,"SPAN8   /   AREA 5                                    PIERS     •     ROUND 13",14,gray,600)
    label(38,84,"Accuracy with matched supervision",31,ink,650)
    label(38,114,"373 panoramas   •   68 room-name groups   •   paired 95% intervals for 12 minus 18 windows",17,gray)
    x0=260
    for tick in range(40,57,4):
        x=x0+(tick-40)*28
        line(x,157,x,301,"#dae2e8",1)
        label(x,150,str(tick),14,gray,400,"middle")
    label(35,151,"8-class mIoU (%)",15,gray,600)
    label(765,150,"18 → 12 windows",15,gray,600)
    for j,(key,name) in enumerate([("raw","Frozen"),("macro","Macro bias"),("balanced","Class balanced")]):
        y=183+49*j
        label(38,y+5,name,18,ink,600)
        a="legacy18_"+key
        b="c4_index_"+key
        l,r=(acc["values"][m][0] for m in (a,b))
        d,lo,hi=acc["delta"][b+"-"+a]
        xy=lambda x:x0+28*(x-40)
        line(xy(l),y,xy(r),y,"#b5c5d3",4)
        for value,c,dx,align in [(l,colors[0],-13,"end"),(r,colors[1],13,"start")]:
            parts.append(f'<circle cx="{xy(value):.2f}" cy="{y}" r="6" fill="{c}"/>')
            label(round(xy(value))+dx,y+5,f"{value:.2f}",15,c,600,align)
        label(765,y+6,f"{d:+.2f}  [{lo:.2f}, {hi:.2f}] pp",18,colors[1],600)
    line(35,319,1022,319,"#c3ced8",1)
    label(38,361,"Calibrated inference on one A800",27,ink,650)
    label(38,391,"FP32   •   12 images × 2 passes   •   macro bias   •   PNG read through CPU label map",17,gray)
    for i,(key,name) in enumerate([("legacy18_macro","18 windows · CPU head"),
                                   ("cpu_macro","12 windows · CPU head"),
                                   ("gpu_macro","12 windows · GPU head")]):
        y=428+i*42
        t=perf["timings"][key]
        x=264+.87*t["mean"]
        label(38,y+5,name,17,ink,500)
        line(264,y,x,y,[colors[0],colors[2],colors[1]][i],19)
        label(round(x)+12,y+6,f'{t["mean"]:.1f} ms',16,ink,600)
        label(1020,y+6,f'{t["peak_mib"]:.0f} MiB',16,gray,500,"end")
    label(38,562,"Mean latency and peak allocated GPU memory. Includes path-specific checks. Excludes text, weights and file writes.",15,gray)
    return "\n".join(parts+["</g>","</svg>",""])


if __name__=="__main__":
    OUT.write_bytes(render().encode("utf8"))
