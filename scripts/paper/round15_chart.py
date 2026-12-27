"""Draw the R15 matched peak comparison from metrics.json with no plotting dependencies."""
import argparse
from html import escape
import json
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "docs/research/round15_memory.svg"


def draw():
    data = json.loads((ROOT/"results/round15/metrics.json").read_bytes())["timing"]["arms"]
    navy, gray, teal, amber = "#152f43", "#455d71", "#00786e", "#bb571e"
    items = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 584" role="img" aria-labelledby="title desc">',
             '<title id="title">Peak allocated GPU memory for visual segmentation</title>',
             '<desc id="desc">Pair fusion removes the 901 MiB merge bottleneck. With common storage improvements the dense control uses 515 MiB and paired I2 plus I3 uses 507 MiB.</desc>',
             '<rect width="1000" height="584" rx="16" fill="#f7fafc"/>',
             '<g font-family="Arial,Helvetica,sans-serif">']
    def label(x,y,txt,size=16,fill=navy,weight=400,anchor="start"):
        items.append(f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(txt)}</text>')
    def rect(x,y,w,h,color,r=0):
        items.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" rx="{r}" fill="{color}"/>')
    label(32,41,"Where does peak GPU memory fall?",28,navy,700)
    label(32,70,"SPAN8  /  A800  /  FP32  /  batch 1  /  I1 off",16,gray)
    label(965,70,"Peak allocated (MiB)",16,gray,600,"end")
    x0 = 295
    factor = .57
    for tick in range(0,1001,200):
        x = x0 + factor*tick
        rect(x,110,1,420,"#d9e3ea")
        label(x,100,str(tick),14,gray,400,"middle")
    label(32,127,"18 views with I2",17,navy,700)
    label(32,352,"Matched controls",17,navy,700)
    rows=[(163,"s18","Old fusion",amber),(206,"s18_drop","Release histories",amber),
          (249,"s18_pair","Fuse one pair at a time",teal),(292,"s18_both","Apply both changes",teal),
          (388,"d18_both","Dense 18, both changes",navy),
          (439,"o12","I2 + I3, full buffers",gray),
          (490,"paired12","I2 + I3, local buffers",teal)]
    for y,key,txt,color in rows:
        n = data[key]["peak"]
        label(32,y+6,txt,16,navy)
        rect(x0,y-11,factor*n,22,color,4)
        label(965,y+6,f"{n:.2f}",17,color,700,"end")
    rect(32,320,933,1,"#c6d6e1")
    label(32,561,"Peak = max(forward, fusion).  These values exclude reserved memory and driver overhead.",16,gray)
    items.append("</g></svg>")
    svg = "\n".join(items)+"\n"
    ElementTree.fromstring(svg)
    return svg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        if TARGET.read_text(encoding="utf8") != draw():
            raise ValueError("Plot differs from metrics")
        print("PASS SVG")
    else:
        TARGET.write_text(draw(), encoding="utf8")
