"""Render the exploratory R50 diagnostics from final public statistics, with no model dependencies."""
import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parents[2] / "results/round50"
FIGURE = HERE / "diagnostics.svg"
INK, TEXT, GRID = "#122d41", "#425f70", "#d7e3eb"
BLUE, TEAL, AMBER = "#1b5596", "#006b62", "#9c4916"
FONT = "Arial, 'Microsoft YaHei', 'PingFang SC', 'Noto Sans CJK SC', sans-serif"
MONO = "Consolas, 'Liberation Mono', monospace"
CONTRASTS = [
    ("ca128-all4096", "原始稀疏与稠密"),
    ("top128-ca128", "取消稀有伪类预留"),
    ("tile128-top128", "分块选取与全局排序"),
    ("grid128-tile128", "固定格点与块内高熵点"),
    ("ca512-ca128", "稀有伪类预留下增加预算"),
    ("top512-top128", "全局熵排序下增加预算"),
    ("tile512-tile128", "分块选取下增加预算"),
    ("packed128-ca128", "改用紧凑旋转位置索引"),
]
WEIGHTING = [("query11_pp", "11 类查询等权"), ("hybrid11_pp", "仅改类间权重"),
             ("pixel11_pp", "11 类像素等权"), ("pixel13_pp", "13 类像素等权")]
COHORTS = [("dense", "DensePASS 100"), ("syn", "SynPASS 80"),
           ("replica", "SynPASS 86"), ("cvrg", "CVRG-Pano 76")]


def values(i1, i2, i3):
    """Check direction, samples and the identities underlying each panel."""
    columns = []
    for domain, size in (("dense", 100), ("cvrg", 76)):
        entry = i2[domain]["raw"]
        if entry["images"] != size or (i2["statistics"]["draws"], i2["statistics"]["seed"]) != (10000, 1234):
            raise ValueError("I2 population or resampling drift")
        points = []
        for pair, _ in CONTRASTS:
            a, b = pair.split("-")
            point = entry["pairs"][pair]["miou"]
            expected = entry["arms"][a]["miou"][0] - entry["arms"][b]["miou"][0]
            if abs(point[0] - expected) > 1e-9:
                raise ValueError("Unpaired I2 contrast " + pair)
            points.append(point)
        columns.append(points)

    table = i1["comparisons"]["active-uniform"]["weighting"]
    weighted = [table[name] for name, _ in WEIGHTING]
    if table["positive_pairs"] != 625 or abs(weighted[-1][0] - 100 * table["net13"][0] / 104137404) > 1e-9:
        raise ValueError("I1 denominators changed")
    for first, second, key in zip(weighted[:-1], weighted[1:], ("between_pp", "within_pp", "scope_pp"), strict=True):
        if abs(second[0] - first[0] - table[key][0]) > 1e-9:
            raise ValueError("I1 decomposition drift")
    differences = []
    for name, label in COHORTS:
        entry = i3["cohorts"][name]
        pair = entry["conditions"]["111-110"]["pp"]
        point = pair["seam_minus_interior"]
        if entry["images"] != int(label.split()[-1]) or abs(point[0] - pair["seam"][0] + pair["interior"][0]) > 1e-9:
            raise ValueError("I3 regional contrast drift")
        differences.append(point)
    for column in [*columns, weighted, differences]:
        for triple in column:
            if len(triple) != 3 or not all(map(math.isfinite, triple)) or triple[1] > triple[2]:
                raise ValueError("Invalid point or interval")
    return columns, weighted, differences


def number(x):
    if x == 0:
        return "0.000"
    for decimals in (3, 4):
        if round(x, decimals) != 0:
            return f"{x:+.{decimals}f}".replace("-", "−")
    return f"{x:+.0e}".replace("-", "−")


def label(root, x, y, value, size=19, color=TEXT, anchor="start", bold=False, mono=False):
    node = ET.SubElement(root, "text", x=str(x), y=str(y), fill=color)
    node.set("text-anchor", anchor)
    node.set("font-size", str(size))
    if mono:
        node.set("font-family", MONO)
    if bold:
        node.set("font-weight", "700")
    node.text = value


def box(root, x, y, w, h, fill, radius=0):
    ET.SubElement(root, "rect", x=str(x), y=str(y), width=str(w), height=str(h), rx=str(radius), fill=fill)


def line(root, x1, y1, x2, y2, stroke=GRID, width=1):
    node = ET.SubElement(root, "line", x1=f"{x1:.2f}", x2=f"{x2:.2f}", y1=str(y1), y2=str(y2), stroke=stroke)
    node.set("stroke-width", str(width))


def dot(root, x, y, color, solid):
    node = ET.SubElement(root, "circle", cx=f"{x:.2f}", cy=str(y), r="5.7", stroke=color,
                         fill=color if solid else "#ffffff")
    node.set("stroke-width", "2.8")


def limits(points):
    high = max(abs(x) for row in points for x in row) or 1.
    unit = 10 ** math.floor(math.log10(high))
    return next(step * unit for step in (1, 1.2, 1.5, 1.6, 2, 2.4, 3, 4, 5, 6, 8, 10, 12)
                if step * unit >= 1.06 * high)


def forest(root, x, top, width, step, points, limit, color, digits_x):
    """Each row is one paired estimate. Axes are centered at zero."""
    def scale(xval):
        return x + width / 2 * (1 + xval / limit)

    bottom = top + len(points) * step
    for i in range(-2, 3):
        value = i * limit / 2
        pos = scale(value)
        line(root, pos, top, pos, bottom, "#6e8492" if not i else GRID, 2 if not i else 1)
        tick = f"{value:+g}".replace("-", "−") if i else "0"
        label(root, pos, bottom + 23, tick, 17, TEXT, "middle", mono=True)
    line(root, x, bottom, x + width, bottom)
    for index, (point, lo, hi) in enumerate(points):
        y = top + step * index + step // 2
        g = ET.SubElement(root, "g")
        text = f"{number(point)}  [{number(lo)}, {number(hi)}]"
        ET.SubElement(g, "title").text = text
        line(g, scale(lo), y, scale(hi), y, color, 3.8)
        for end in (lo, hi):
            line(g, scale(end), y - 6, scale(end), y + 6, color, 2.2)
        dot(g, scale(point), y, color, lo > 0 or hi < 0)
        label(g, digits_x, y + 7, text, 19 if len(text) <= 24 else 17, INK, "middle", mono=True)


def render(i1, i2, i3):
    (dense, cvrg), weighted, differences = values(i1, i2, i3)
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1600", height="1196",
                     viewBox="0 0 1600 1196", role="img")
    svg.set("font-family", FONT)
    svg.set("aria-labelledby", "title desc")
    ET.SubElement(svg, "title", id="title").text = "PIERS R50 稀疏记忆跨域诊断与文本、环形布局分析"
    ET.SubElement(svg, "desc", id="desc").text = (
        "上图在两个数据集上比较八种无文本记忆干预的全图 mIoU 差。下图分别显示文本取样的计权变化及环形布局的接缝与内部增益差。"
        "各行标注点估计和逐项百分位区间。")
    box(svg, 0, 0, 1600, 1196, "#ffffff")
    box(svg, 36, 25, 7, 66, TEAL)
    label(svg, 61, 53, "PIERS  ·  R50   稀疏记忆的跨域表现", 34, INK, bold=True)
    label(svg, 61, 88, "探索性分析   /   差值均为前者减后者，单位为百分点。横线表示逐项 95% 区间。", 20)
    for x, filled, text in ((1182, True, "区间不含零"), (1387, False, "区间含零")):
        dot(svg, x, 50, INK, filled)
        label(svg, x + 17, 57, text, 20, INK)

    label(svg, 36, 143, "I2   记忆选择", 25, INK, bold=True)
    label(svg, 36, 173, "12 窗环形观测，关闭文本", 19)
    shared = limits(dense + cvrg)
    for x, name, color in ((344, "DensePASS  ·  100 张", BLUE), (968, "CVRG-Pano  ·  76 张", TEAL)):
        label(svg, x, 143, name, 24, color, bold=True)
        label(svg, x + 140, 174, "13 类全图 mIoU 差", 19, TEXT, "middle")
        label(svg, x + 456, 174, "点估计  [95% 区间]", 19, TEXT, "middle")
    top, step = 188, 58
    for i, (pair, name) in enumerate(CONTRASTS):
        y = top + i * step
        if i == 0 or i % 2 == 0:
            box(svg, 28, y, 1544, step, "#e8f2f6" if i == 0 else "#f5f8fa")
        label(svg, 40, y + 24, name, 20, INK, bold=(i == 0))
        label(svg, 40, y + 47, pair.replace("-", " − "), 17, TEXT, mono=True)
    line(svg, 28, top, 1572, top)
    line(svg, 934, 120, 934, 682)
    forest(svg, 344, top, 280, step, dense, shared, BLUE, 800)
    forest(svg, 968, top, 280, step, cvrg, shared, TEAL, 1424)
    label(svg, 39, 710, "数字表示每个历史窗保留的位置数。两列共用横轴刻度，分块策略在每块内选最高熵点。旋转索引对照仍使用原位置嵌入。", 19)

    line(svg, 30, 734, 1570, 734)
    line(svg, 798, 758, 798, 1074)
    for x, title, subtitle, rows, series, color in (
        (36, "I1   改变计权方式后的收益", "CVRG-Pano 按需 40 视图减均匀 40 视图", WEIGHTING, weighted, AMBER),
        (834, "I3   接缝增益减内部增益", "环形减线性布局的区域 mIoU 差，再作区域间差分（111 − 110）", COHORTS, differences, TEAL),
    ):
        label(svg, x, 777, title, 25, color, bold=True)
        label(svg, x, 810, subtitle, 19)
        for i, (_, title) in enumerate(rows):
            label(svg, x, 856 + 48 * i, title, 19, INK)
        forest(svg, x + 171, 825, 245, 48, series, limits(series), color, x + 589)
    label(svg, 36, 1076, "第二行按类真值总面积计权，类内仍按正查询等权。", 18)
    label(svg, 834, 1076, "固定文本与稀疏记忆。正值表示环形布局在接缝的相对增益更大。", 18)
    box(svg, 28, 1100, 1544, 80, "#edf3f6", 5)
    label(svg, 44, 1131, "按图像或已知地点配对重采样 10,000 次，种子 1234。I1 与 I3 的横轴分别定标。各区间未经多重比较校正。", 19)
    label(svg, 44, 1162, "重复使用已有评测集。CVRG-Pano 的地点分组未知，重采样结果仅反映图像级敏感性。不同数据集之间不作逐图配对。", 19)
    ET.indent(svg)
    return ET.tostring(svg, encoding="utf-8", xml_declaration=True) + b"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("render", "verify"))
    args = parser.parse_args()
    data = [json.loads((HERE / f).read_bytes()) for f in ("i1.json", "i2/metrics.json", "i3.json")]
    figure = render(*data)
    if args.stage == "render" and not FIGURE.exists():
        with FIGURE.open("xb") as output:
            output.write(figure)
    if FIGURE.read_bytes().replace(b"\r\n", b"\n") != figure:
        raise ValueError("Figure differs from archived data")
    print("PASS", args.stage, FIGURE.name)
