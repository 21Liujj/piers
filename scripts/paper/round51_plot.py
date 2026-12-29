"""Render PIERS R51 diagnostics using the three public reports and the R50 SVG primitives."""
import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from round50_plot import AMBER, BLUE, FONT, INK, TEAL, TEXT, box, dot, forest, label, limits, line, number

HERE = Path(__file__).resolve().parents[2] / "results/round51"
FIGURE = HERE / "diagnostics.svg"
CELLS = ("mixRand", "mixRandP", "mixEnt", "mixEntP", "tileRand", "tileRandP", "tile128", "tileEntP")
FACTORS = (("layout", 4, "连续分块 − 随机分组"), ("entropy", 2, "高熵优先 − 随机优先"),
           ("reserve", 1, "预留稀有伪类 − 不预留"))
TERMS = [row[2] for row in FACTORS] + ["分块高熵 − 匹配对照"]
COSTS = (0, 1, 5, 10)
DOMAINS = (("dense", "DensePASS", 100), ("cvrg", "CVRG-Pano", 76))
MODES = (("raw", "无文本"), ("text", "160 视图"))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def triple(values):
    check(len(values) == 3 and all(map(math.isfinite, values)) and values[1] <= values[2], "Invalid interval")
    return values


def same(a, b, message):
    check(abs(a - b) < 1e-8, message)


def contrast(entry, new, old):
    result = entry["pairs"][new + "-" + old]
    for metric in ("miou", "recall", "alarms", "fp_absent"):
        diff = entry["arms"][new][metric][0] - entry["arms"][old][metric][0]
        same(triple(result[metric])[0], diff, "Pair drift " + metric)
    same(result["added"][0] - result["withdrawn"][0], result["alarms"][0], "Alarm accounting")
    return result


def prepare(main, i3, i1):
    check(main["counts"] == i3["counts"], "I2 and I3 refer to different count archives")
    check((main["statistics"]["draws"], main["statistics"]["seed"]) == (10000, 1234), "Bootstrap drift")
    profiles, scan, risks = [], [], []
    for domain, title, count in DOMAINS:
        raw = main[domain]["raw"]
        points = []
        for key, bit, _ in FACTORS:
            edge = [raw["arms"][CELLS[i | bit]]["miou"][0] - raw["arms"][CELLS[i]]["miou"][0]
                    for i in range(8) if not i & bit]
            values = triple(raw["effects"]["miou"][key])
            same(sum(edge) / 4, values[0], "Main effect drift " + key)
            points.append(values)
        points.append(contrast(raw, "tile128", "matched")["miou"])
        profiles.append(points)
        for mode, name in MODES:
            entry = main[domain][mode]
            check(entry["images"] == i3[domain]["images"] == count, "Cohort drift")
            statistic = triple(i3[domain][mode]["interaction"]["seam"])
            pairs = entry["pairs"]
            same(statistic[0], pairs["shiftRev-shift"]["seam"][0] - pairs["reverse-ca128"]["seam"][0],
                 "Phase by order interaction drift")
            scan.append((title + "  " + name, statistic))
            if domain == "cvrg":
                check(entry["negative"] == 211 and entry["positive"] == 625, "CVRG denominator drift")
                for arm in ("tile128", "guard"):
                    row = contrast(entry, arm, "ca128")
                    passed = (row["miou"][1] > 0 and row["recall"][0] >= 0
                              and row["added"][0] == 0 and row["fp_absent"][0] <= 0)
                    risks.append((name, arm, row, passed))
    change = i1["contrasts"]["active-uniform"]
    penalties = []
    for weight in COSTS:
        values = triple(change["cost_grid"][f"{weight},{weight}"]["net"])
        expected = change["recall_pp"][0] - weight * (change["A_pp"][0] + change["L_pp"][0])
        same(values[0], expected, "Equal-price net accounting drift")
        penalties.append(values)
    return profiles, risks, penalties, scan


def interval_text(v):
    point, low, high = map(number, v)
    return f"{point}  [{low}, {high}]"


def memory(svg, profiles):
    label(svg, 36, 142, "I2   记忆选点与全图 mIoU", 25, INK, bold=True)
    label(svg, 36, 174, "每历史窗 128 个位置，关闭文本", 18)
    for x, (_, title, count), color in zip((344, 968), DOMAINS, (BLUE, TEAL), strict=True):
        label(svg, x, 142, f"{title}  ·  {count} 张", 24, color, bold=True)
        label(svg, x + 140, 174, "13 类 mIoU 差", 19, TEXT, "middle")
        label(svg, x + 456, 174, "点估计  [95% 区间]", 19, TEXT, "middle")
    top, step = 188, 52
    for i, text in enumerate(TERMS):
        y = top + step * i
        if i == 0 or i == 3:
            box(svg, 28, y, 1544, step, "#e8f2f6" if i == 0 else "#f3f6f9")
        label(svg, 42, y + 33, text, 20, INK, bold=(i == 0))
    line(svg, 28, top, 1572, top)
    line(svg, 28, top + step * 3, 1572, top + step * 3)
    line(svg, 934, 120, 934, 426)
    scale = limits(profiles[0] + profiles[1])
    for x, points, color in zip((344, 968), profiles, (BLUE, TEAL), strict=True):
        forest(svg, x, top, 280, step, points, scale, color, x + 456)
    label(svg, 39, 453, "前三行为八组析因实验的主效应，各自在另外两项因素的四种组合上取平均。末行另按伪类别与熵分箱匹配，比较 tile128 与 matched。", 19)


def table(svg, rows):
    line(svg, 30, 477, 1570, 477)
    label(svg, 36, 518, "I2   精度与误报", 25, INK, bold=True)
    label(svg, 254, 518, "CVRG-Pano  ·  各策略均减去相同文本条件下的原始稀疏路径 ca128", 20)
    cols = (112, 261, 507, 836, 1102, 1313, 1492)
    headers = ("文本条件", "策略", "全图 mIoU 差", "正查询召回差", "报警新增 / 撤回", "缺席误报像素差", "联合判据")
    box(svg, 28, 539, 1544, 42, "#e8f2f6")
    for x, title in zip(cols, headers, strict=True):
        label(svg, x, 568, title, 19, INK, "middle", True)
    for i, (mode, arm, record, passes) in enumerate(rows):
        y = 581 + 43 * i
        if i >= 2:
            box(svg, 28, y, 1544, 43, "#f3f6f9")
        if i == 2:
            line(svg, 28, y, 1572, y)
        added, withdrawn = (int(record[key][0]) for key in ("added", "withdrawn"))
        pixels = int(record["fp_absent"][0])
        change = f"{pixels:+,}".replace("-", "−") if pixels else "0"
        cells = (mode, arm, interval_text(record["miou"]), interval_text(record["recall"]),
                 f"{added} / {withdrawn}", change, "通过" if passes else "未通过")
        for col, (x, text) in enumerate(zip(cols, cells, strict=True)):
            paint = (TEAL if passes else AMBER) if col == 6 else INK
            label(svg, x, y + 28, text, 19 if len(text) <= 24 else 17, paint, "middle",
                  bold=(col == 6), mono=(1 <= col <= 5))
    line(svg, 28, 753, 1572, 753)
    label(svg, 39, 783, "tile128 为分块高熵策略，guard 需同时运行两条路径。联合判据要求 mIoU 差的区间下界为正、召回点估计不降、无新增报警且缺席误报面积不增。", 18)
    label(svg, 39, 811, "召回按 625 个正查询等权。211 个缺席查询中，原生有效预测面积达到 16 像素即报警。误报面积统计含未触发报警的预测。", 18)


def supplementary(svg, penalties, scan):
    line(svg, 30, 837, 1570, 837)
    line(svg, 798, 856, 798, 1207)
    label(svg, 36, 880, "I1   两类代价等权时的净收益", 25, AMBER, bold=True)
    label(svg, 36, 912, "CVRG-Pano  ·  按需 40 视图减均匀 40 视图", 19)
    label(svg, 834, 880, "I3   接缝 mIoU 的起点与顺序交互", 25, TEAL, bold=True)
    label(svg, 834, 912, "起点平移 256 列后的逆序增益，减去原起点的逆序增益", 19)
    for j, (w, (title, _)) in enumerate(zip(COSTS, scan, strict=True)):
        label(svg, 40, 957 + j * 48, f"代价系数 {w}", 19, INK)
        label(svg, 834, 957 + j * 48, title, 18, INK)
    points = [v for _, v in scan]
    forest(svg, 190, 926, 275, 48, penalties, limits(penalties), AMBER, 630)
    forest(svg, 1052, 926, 206, 48, points, limits(points), TEAL, 1424)
    label(svg, 36, 1172, "净收益 = 召回差 − 系数 ×（缺席误报面积增量率 + 大面积查询净损失率）。", 18)
    label(svg, 36, 1200, "两项均按全体有效像素归一。大面积指单图单类真值至少 10 万像素。", 18)
    label(svg, 834, 1172, "同一起点下保持窗口与融合顺序固定，仅反转每组三窗的读取顺序。", 18)
    label(svg, 834, 1200, "交互为正表示平移后逆序相对正序的增益更大，或损失更小。", 18)


def render(main, i3, i1):
    profiles, risks, penalties, scan = prepare(main, i3, i1)
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1600", height="1322",
                     viewBox="0 0 1600 1322", role="img")
    svg.set("font-family", FONT)
    svg.set("aria-labelledby", "title desc")
    ET.SubElement(svg, "title", id="title").text = "PIERS R51 记忆选点、缺席误报与接缝交互"
    ET.SubElement(svg, "desc", id="desc").text = (
        "上图是无文本记忆析因主效应和匹配对照。中表列出分块与双路径保护的精度、召回和误报变化。"
        "下图显示文本校正的代价敏感性和起点与顺序交互。所有区间为逐项 95% 百分位区间。")
    box(svg, 0, 0, 1600, 1322, "#ffffff")
    box(svg, 36, 25, 7, 66, TEAL)
    label(svg, 61, 53, "PIERS  ·  R51   记忆选点与预测风险", 34, INK, bold=True)
    label(svg, 61, 88, "探索性分析   /   率差和收益以百分点计。点为估计值，横线及方括号为逐项 95% 区间。", 20)
    for x, filled, text in ((1182, True, "区间不含零"), (1387, False, "区间含零")):
        dot(svg, x, 50, INK, filled)
        label(svg, x + 17, 57, text, 20, INK)
    memory(svg, profiles)
    table(svg, risks)
    supplementary(svg, penalties, scan)
    box(svg, 28, 1224, 1544, 80, "#edf3f6", 5)
    label(svg, 44, 1255, "各数据集内按图配对重采样 10,000 次，种子 1234。I2 两列共用横轴，I1 和 I3 分别定标。区间未经多重比较校正。", 19)
    label(svg, 44, 1286, "沿用既有数据集。CVRG-Pano 缺少逐图地点分组，区间只反映图像级敏感性。不同数据集之间不作逐图配对。", 19)
    ET.indent(svg)
    return ET.tostring(svg, encoding="utf-8", xml_declaration=True) + b"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("render", "verify"))
    args = parser.parse_args()
    data = [json.loads((HERE / f).read_bytes()) for f in ("metrics.json", "i3.json", "i1.json")]
    result = render(*data)
    if args.stage == "render" and not FIGURE.exists():
        with FIGURE.open("xb") as stream:
            stream.write(result)
    check(FIGURE.read_bytes().replace(b"\r\n", b"\n") == result, "R51 plot changed")
    print("PASS", args.stage, FIGURE.name)
