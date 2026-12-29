"""Render the two prespecified CVRG-Pano contrasts from the public reports. Standard library only."""
import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


PUBLIC = Path(__file__).resolve().parents[2] / "results/round48_49/cvrg"
FIGURE = PUBLIC / "contrasts.svg"
INK, SECONDARY, GUIDE = "#182f41", "#475f70", "#d8e1e6"
BLUE, TEAL = "#175796", "#006e68"
MONO = "Consolas, 'Liberation Mono', monospace"
FONT = "Arial, 'PingFang SC', 'Microsoft YaHei', 'Noto Sans CJK SC', sans-serif"
LEFT, RIGHT = 330, 790

# Difference keys match the paired analysis. The first row is always the primary.
R48 = [
    ("active-uniform", "按需 40 − 均匀 40", ""),
    ("active-low", "按需 40 − 低分歧 40", ""),
    ("active-word_median", "按需 40 − 十组错词中位数", ""),
    ("active-raw", "按需 40 − 无文本", ""),
    ("active-full", "按需 40 − 完整 160", ""),
    ("robust-active", "选择性传播 − 按需 40", ""),
]
R49 = [
    ("111-000", "111 − 000", "三模块联合"),
    ("111-011", "111 − 011", "文本校正"),
    ("111-101", "111 − 101", "稀疏记忆"),
    ("111-110", "111 − 110", "环形观测"),
    ("111-D18", "111 − D18", "稠密 18 窗"),
    ("111-D18T", "111 − D18T", "稠密 18 窗加文本"),
]


def label(parent, x, y, value, size=19, *, fill=INK, anchor="start", bold=False, numeric=False):
    el = ET.SubElement(parent, "text", x=str(x), y=str(y), fill=fill)
    el.set("text-anchor", anchor)
    el.set("font-size", str(size))
    if bold:
        el.set("font-weight", "700")
    if numeric:
        el.set("font-family", MONO)
    el.text = value


def line(parent, x1, y1, x2, y2, color=GUIDE, width=1):
    el = ET.SubElement(parent, "line", x1=f"{x1:.3f}", x2=f"{x2:.3f}", y1=str(y1), y2=str(y2), stroke=color)
    el.set("stroke-width", str(width))


def marker(parent, x, y, primary, color):
    if primary:
        ET.SubElement(parent, "path", d=f"M{x:.3f} {y-9} l9 9 -9 9 -9 -9 Z", fill=color)
    else:
        el = ET.SubElement(parent, "circle", cx=f"{x:.3f}", cy=str(y), r="5.5", fill="#fff", stroke=color)
        el.set("stroke-width", "3")


def signed(value):
    # Never show a nonzero endpoint as a signed zero.
    if value == 0:
        return "0.000"
    for n in (3, 4, 5):
        if round(value, n):
            return f"{value:+.{n}f}".replace("-", "−")
    return f"{value:+.1e}".replace("-", "−")


def scale(triples):
    """Keep zero at center. Choose a readable scale independently for each outcome."""
    extent = max(abs(value) for triple in triples for value in triple)
    target = 1.06 * (extent or 1) / 3
    unit = 10 ** math.floor(math.log10(target))
    return next(step * unit for step in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if step * unit >= target)


def panel(svg, top, quality, key, metric, title, sample, rows, color, tint):
    group = ET.SubElement(svg, "g")
    ET.SubElement(group, "title").text = title
    result = quality[key]
    if quality["primary"][key] != rows[0][0] + "/" + metric or (result["images"], result["positive"]) != (76, 625):
        raise ValueError("Different primary or population")
    triples = [result["pairs"][pair][metric] for pair, *_ in rows]
    for (pair, *_), (point, lower, upper) in zip(rows, triples, strict=True):
        new, old = pair.split("-")
        expected = result["arms"][new][metric][0] - result["arms"][old][metric][0]
        if not all(map(math.isfinite, (point, lower, upper))) or lower > upper or abs(point - expected) > 1e-9:
            raise ValueError("Invalid paired estimate for " + pair)
    step = scale(triples)
    center = (LEFT + RIGHT) / 2

    def coord(value):
        return center + (RIGHT - LEFT) * value / (6 * step)

    label(group, 40, top, title, 24, fill=color, bold=True)
    label(group, 410, top, sample, 18, fill=SECONDARY)
    for x, heading in ((861, "点估计"), (1030, "95% 区间"), (1196, "区间位置")):
        label(group, x, top, heading, 18, anchor="middle", fill=SECONDARY)
    start, axis = top + 24, top + 24 + len(rows) * 41
    ET.SubElement(group, "rect", x="30", y=str(start), width="1220", height="41", fill=tint)
    line(group, 30, start, 1250, start)
    for i in range(-3, 4):
        x = coord(i * step)
        line(group, x, start, x, axis, "#617785" if i == 0 else GUIDE, 2 if i == 0 else 1)
        tick = "0" if i == 0 else f"{i*step:+g}".replace("-", "−")
        label(group, x, axis + 23, tick, 16, anchor="middle", fill=SECONDARY, numeric=True)
    line(group, LEFT, axis, RIGHT, axis)
    for i, ((pair, name, note), values) in enumerate(zip(rows, triples, strict=True)):
        row = ET.SubElement(group, "g")
        point, lower, upper = values
        status = "高于零" if lower > 0 else ("低于零" if upper < 0 else "含零")
        text = f"[{signed(lower)}, {signed(upper)}]"
        ET.SubElement(row, "title").text = f"{pair}  {signed(point)} {text}  {status}"
        y = start + 21 + 41 * i
        primary = i == 0
        paint = color if primary else INK
        label(row, 42, y + 6, name, 20, fill=paint, bold=primary)
        if note:
            label(row, 178, y + 6, note, 18, fill=SECONDARY)
        line(row, coord(lower), y, coord(upper), y, color, 4 if primary else 3)
        for end in (lower, upper):
            line(row, coord(end), y - 6, coord(end), y + 6, color, 2)
        marker(row, coord(point), y, primary, color)
        label(row, 861, y + 6, signed(point), 19, anchor="middle", fill=paint, bold=primary, numeric=True)
        label(row, 1030, y + 6, text, 18, anchor="middle", fill=paint, numeric=True)
        label(row, 1196, y + 6, status, 18, anchor="middle", fill=paint, bold=primary)


def costs(svg, report):
    if len(report["blocks"]) != 28 or "A800" not in report["device"][0]:
        raise ValueError("Different timing design or device")
    group = ET.SubElement(svg, "g")
    ET.SubElement(group, "title").text = "单图实测开销"
    ET.SubElement(group, "rect", x="30", y="800", width="1220", height="142", fill="#f0f5f7")
    label(group, 48, 836, "A800 单图实测", 21, bold=True)
    label(group, 48, 880, "平均时延（ms）", 19)
    label(group, 48, 920, "设备能耗（J）", 19)
    line(group, 48, 850, 1230, 850, "#c5d3dc")
    columns = (("uniform", "均匀 40"), ("active", "按需 40"), ("011", "无文本 011"),
               ("111", "完整 160（111）"), ("D18", "稠密 D18"))
    for i, (key, heading) in enumerate(columns):
        arm = report["arms"][key]
        x = 310 + i * 205
        label(group, x, 836, heading, 19, anchor="middle", bold=True)
        for y, value in ((880, arm["mean_ms"][0]), (920, arm["joules"])):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Invalid timing value")
            label(group, x, y, f"{value:.2f}", 20, anchor="middle", numeric=True)


def render(quality, timing):
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 1280 1040",
                     width="1280", height="1040", role="img")
    svg.set("font-family", FONT)
    svg.set("aria-labelledby", "title description")
    ET.SubElement(svg, "title", id="title").text = "PIERS 在 CVRG-Pano 官方测试集上的配对评测"
    ET.SubElement(svg, "desc", id="description").text = (
        "上图比较 11 类正查询召回，下图比较 13 类全图 mIoU。点为配对差值，横线为逐项 95% 区间。"
        "两个面板各自以零为中心。表格列出独占 GPU 单图时延及能耗。")
    ET.SubElement(svg, "rect", width="1280", height="1040", fill="#ffffff")
    label(svg, 40, 48, "PIERS  ·  CVRG-Pano 外部评测", 31, bold=True)
    label(svg, 40, 83, "各行均为前者减后者，正值表示前者更高。两图横轴刻度分别设置。", 19, fill=SECONDARY)
    for x, primary, name in ((982, True, "主对照"), (1115, False, "辅助对照")):
        marker(svg, x, 47, primary, INK)
        label(svg, x + 20, 53, name)
    panel(svg, 132, quality, "r48", "recall", "R48  正查询召回差（百分点）",
          "11 类 · 625 对正查询 · 数字为文本视图数", R48, BLUE, "#eaf3fc")
    panel(svg, 475, quality, "r49", "miou", "R49  全图 mIoU 差（百分点）",
          "13 类 · 12 窗消融 · D18 与 D18T 为 18 窗参照", R49, TEAL, "#e7f5f2")
    costs(svg, timing)
    label(svg, 40, 977, "同一批 76 张图按图配对重采样 10,000 次，给出逐项 95% 百分位区间。独立地点数未知，区间仅描述图像级敏感性。", 18, fill=SECONDARY)
    label(svg, 40, 1010, "计时使用 12 张图，每图重复两次，排除预热。计入从已解码 RGB 到原生掩码的在线推理，能耗按整组测量后折算到单图。", 18, fill=SECONDARY)
    ET.indent(svg)
    return ET.tostring(svg, encoding="utf-8", xml_declaration=True) + b"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("render", "verify"))
    args = parser.parse_args()
    output = render(json.loads((PUBLIC / "metrics.json").read_bytes()),
                    json.loads((PUBLIC / "cost/metrics.json").read_bytes()))
    if args.stage == "render" and not FIGURE.exists():
        with FIGURE.open("xb") as stream:
            stream.write(output)
    if FIGURE.read_bytes().replace(b"\r\n", b"\n") != output:
        raise ValueError("Figure differs from public reports")
    print("PASS", args.stage, FIGURE.name)
