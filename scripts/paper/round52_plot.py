"""Compare frozen PIERS contrasts using only the public CVRG-Pano and PalmCity reports."""
import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from round50_plot import BLUE, FONT, INK, TEAL, TEXT, box, dot, forest, label, limits, line

RESULTS = Path(__file__).resolve().parents[2] / "results"
CVRG = RESULTS / "round48_49/cvrg/metrics.json"
PALM = RESULTS / "round52/metrics.json"
FIGURE = PALM.with_name("transfer.svg")
DOMAINS = (("CVRG-Pano", 76, BLUE), ("PalmCity", 84, TEAL))
ROWS = (
    ("联合 全图 mIoU", "111-000", "miou"),
    ("I1 正查询召回", "111-011", "recall"),
    ("I2 全图 mIoU", "111-101", "miou"),
    ("I3 接缝 mIoU", "111-110", "seam"),
    ("I3 内部 mIoU", "111-110", "interior"),
    ("40 视图召回", "active-uniform", "recall"),
)
EVENTS = ("111-000", "111-011", "111-101", "111-110", "active-uniform", "active-011", "uniform-011")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def prepare(report, domain):
    """R48 calls the same frozen 011 mask 'raw'. Retain direct alarm transitions."""
    name, n, _ = domain
    stats = report["statistics"]
    check((stats["draws"], stats["seed"]) == (10000, 1234), "Different resampling")
    if name == "CVRG-Pano":
        system, budget = report["r49"], report["r48"]
        check(report["aliases"]["r48"]["raw"] == "011" and report["aliases"]["r48"]["full"] == "111",
              "R48 aliases changed")
        for key in ("images", "valid", "positive", "negative"):
            check(system[key] == budget[key], "Different CVRG populations")
        for arm, alias in (("011", "raw"), ("111", "full")):
            for metric in ("recall", "miou", "alarms"):
                check(abs(system["arms"][arm][metric][0] - budget["arms"][alias][metric][0]) < 1e-9,
                      "Unpaired R48/R49 anchors")
    else:
        system = budget = report
        check(report["classes"][6] == "traffic light", "Changed class order")
    pos, neg = system["positive"], system["negative"]
    support = system["positives_per_class"]
    check(system["images"] == n and pos + neg == 11 * n and sum(support) == pos, "Query denominator drift")
    checked, events = {}, []
    for key in EVENTS:
        data = budget if key.startswith(("active", "uniform")) else system
        pair = key.replace("-011", "-raw") if name == "CVRG-Pano" and data is budget else key
        new, old = pair.split("-")
        entry = data["pairs"][pair]
        for metric in ("alarms", "recall", "miou", "seam", "interior"):
            values = entry[metric]
            diff = data["arms"][new][metric][0] - data["arms"][old][metric][0]
            check(len(values) == 3 and all(map(math.isfinite, values)) and values[1] <= values[2]
                  and abs(diff - values[0]) < 1e-9, "Invalid contrast " + pair + "/" + metric)
        added, withdrawn = entry["added"][0], entry["withdrawn"][0]
        check(added - withdrawn == entry["alarms"][0] and added + withdrawn <= neg
              and all(0 <= x == int(x) for x in (added, withdrawn)), "Alarm accounting drift")
        events.append(f"{int(added)} / {int(withdrawn)}")
        checked[key] = entry
    low = system["support"]["111-011"]
    check(0 <= low["low_harmed"] <= low["low_positive"] <= pos and low["low_pp"][0] <= 0
          and abs(low["low_pp"][0] + low["high_pp"][0] - checked["111-011"]["recall"][0]) < 1e-9,
          "Invalid I1 support decomposition")
    points = [checked[pair][metric] for _, pair, metric in ROWS]
    return dict(points=points, events=events, positive=pos, negative=neg, low=low["low_positive"],
                light=support[6])


def contrasts(svg, columns):
    top, step = 183, 57
    label(svg, 40, 139, "指标", 22, INK, bold=True)
    label(svg, 365, 139, "配对方向", 21, INK, "end", True)
    label(svg, 40, 169, "差值均以百分点计", 19)
    for i, (text, pair, _) in enumerate(ROWS):
        y = top + i * step
        if i in (0, 5):
            box(svg, 28, y, 1544, step, "#e9f2f7")
        elif i in (3, 4):
            box(svg, 28, y, 1544, step, "#f4f7f9")
        label(svg, 40, y + 36, text, 21, INK, bold=(i == 0))
        label(svg, 365, y + 36, pair.replace("-", " − "), 18, TEXT, "end", mono=True)
    line(svg, 28, top, 1572, top)
    line(svg, 977, 114, 977, top + len(ROWS) * step)
    scale = limits([v for col in columns for v in col["points"]])
    for x, (name, n, color), col in zip((398, 998), DOMAINS, columns, strict=True):
        label(svg, x, 139, f"{name} · {n} 张", 24, color, bold=True)
        label(svg, x + 556, 139, f'{col["positive"]} 正查询 / {col["negative"]} 缺席查询', 19, TEXT, "end")
        label(svg, x + 122, 169, "配对差", 19, TEXT, "middle")
        label(svg, x + 427, 169, "点估计  [95% 区间]", 19, TEXT, "middle")
        forest(svg, x, top, 244, step, col["points"], scale, color, x + 427)
    label(svg, 40, 584, "三位代码依次表示文本校正、稀疏记忆与环形布局，1 为启用。均使用 12 个视觉窗口。active 与 uniform 在 011 上分别按需和均匀取 40 个文本视图。", 19)


def alarms(svg, columns):
    line(svg, 28, 606, 1572, 606)
    label(svg, 40, 647, "缺席报警   新增 / 撤回", 25, INK, bold=True)
    label(svg, 375, 647, "每张图的每个类别计一次查询。真值缺席时，在原生有效区域预测该类至少 16 像素即报警。", 20)
    box(svg, 28, 665, 1544, 42, "#e9f2f7")
    label(svg, 40, 693, "数据集", 20, INK, bold=True)
    xs = [283 + 196 * i for i in range(len(EVENTS))]
    for x, pair in zip(xs, EVENTS, strict=True):
        label(svg, x, 693, pair.replace("-", " − "), 18, INK, "middle", mono=True)
    for i, ((name, _, color), col) in enumerate(zip(DOMAINS, columns, strict=True)):
        y = 739 + 46 * i
        label(svg, 40, y, name, 21, color, bold=True)
        for x, value in zip(xs, col["events"], strict=True):
            label(svg, x, y, value, 22, INK, "middle", mono=True)
    line(svg, 970, 665, 970, 802)
    line(svg, 28, 802, 1572, 802)


def render(cvrg, palm):
    columns = [prepare(d, domain) for d, domain in zip((cvrg, palm), DOMAINS, strict=True)]
    a, b = columns
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1600", height="1000",
                     viewBox="0 0 1600 1000", role="img")
    svg.set("font-family", FONT)
    svg.set("aria-labelledby", "title desc")
    ET.SubElement(svg, "title", id="title").text = "PIERS R48–49 与 R52 跨数据集配对结果"
    ET.SubElement(svg, "desc", id="desc").text = (
        "在 CVRG-Pano 与 PalmCity 各自的样本内，比较相同冻结策略的全图与分区 mIoU、正查询召回，"
        "并列出缺席报警的新增与撤回事件。各列共用横轴，各区间仅反映图像级敏感性。")
    box(svg, 0, 0, 1600, 1000, "#ffffff")
    box(svg, 36, 24, 7, 66, TEAL)
    label(svg, 61, 52, "PIERS  ·  两个真实全景数据集上的冻结策略对照", 33, INK, bold=True)
    label(svg, 61, 88, "R48–49 与 R52   /   各列在同一批图像上作配对差，两列共用横轴。横线为逐项 95% 区间。", 20)
    for x, solid, text in ((1182, True, "区间不含零"), (1387, False, "区间含零")):
        dot(svg, x, 50, INK, solid)
        label(svg, x + 17, 57, text, 20, INK)
    contrasts(svg, columns)
    alarms(svg, columns)
    box(svg, 28, 821, 1544, 159, "#eff4f7", 6)
    notes = (
        "mIoU 先汇总原生混淆矩阵，再对 13 类等权平均，空并集记零。接缝取左右各 1/16 图宽，内部为其余区域。召回与报警限前 11 类，正查询等权。",
        f'011 的规范网格预测不足 16 像素时，文本不能为该类新增像素。此类正查询在 CVRG-Pano 有 {a["low"]} 项，在 PalmCity 有 {b["low"]} 项。',
        f'两套标注均映射至 PIERS 类别。交通灯真值仅见于 CVRG-Pano 的 {a["light"]} 张图和 PalmCity 的 {b["light"]} 张图，稀有类别的估计容易受个别图像影响。',
        "各数据集内按图配对重采样 10,000 次，种子 1234。百分位区间未经多重比较校正。地点分组未知，区间只反映图像级敏感性。",
    )
    for i, text in enumerate(notes):
        label(svg, 44, 853 + 35 * i, text, 19)
    ET.indent(svg)
    return ET.tostring(svg, encoding="utf-8", xml_declaration=True) + b"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("render", "verify"))
    args = parser.parse_args()
    result = render(json.loads(CVRG.read_bytes()), json.loads(PALM.read_bytes()))
    if args.stage == "render" and not FIGURE.exists():
        with FIGURE.open("xb") as stream:
            stream.write(result)
    check(FIGURE.read_bytes().replace(b"\r\n", b"\n") == result, "R52 plot changed")
    print("PASS", args.stage, FIGURE.name)
