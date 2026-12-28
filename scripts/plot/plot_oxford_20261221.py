"""Draw the model diagram and nested-LOSO comparison from saved summaries.

Usage, from the project root
    python scripts/plot/plot_oxford_20261221.py --architecture-only
    python scripts/plot/plot_oxford_20261221.py

No training, inference, checkpoint reads or subject-level results.
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "paper/results/20261221_oxford"
HISTORY = ROOT / "paper/results/20261221_pretrained_history/summary.csv"
INK, MUTED, LIGHT = "#122F46", "#486277", "#D6E3EA"
RAW, RANDOM, PRE = "#56677A", "#B54B20", "#00766A"
BLUE, PALE, GREEN = "#155B94", "#EFF6FC", "#EBF7F4"
COPYRIGHT = "SSL-Wearables   ·   Copyright © 2022, University of Oxford"
WIDTH = 1280
# Grouped by input and encoder. E2 and S12 are deliberately separate rows.
GROUPS = [
    ("原始六轴", [
        ("028", "E0", "E0   直接训练", RAW),
    ]),
    ("SLIP", [
        ("028", "APRETRAIN", "末层随机冻结", RANDOM),
        ("028", "E2", "E2   末层预训练", PRE),
        ("071", "S4", "S4   第 4 块", PRE),
        ("071", "S8", "S8   第 8 块", PRE),
        ("071", "S12", "S12   第 12 块", PRE),
    ]),
    ("LIMU-BERT", [
        ("076", "L0", "L0   原始六轴", RAW),
        ("076", "L4", "L4   随机冻结", RANDOM),
        ("071", "L3", "L3   预训练", PRE),
    ]),
    ("HARNet5", [
        ("076", "H0", "H0   原始三轴", RAW),
        ("076", "H2", "H2   随机冻结", RANDOM),
        ("076", "H1", "H1   预训练", PRE),
    ]),
]


def fonts():
    base = Path("/usr/share/fonts/opentype/noto")
    for f in base.glob("NotoSansCJK-*.ttc"):
        fm.fontManager.addfont(str(f))
    installed = {f.name for f in fm.fontManager.ttflist}
    family = next((s for s in (
        "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC",
        "Microsoft YaHei", "WenQuanYi Micro Hei", "Noto Sans CJK JP",
    ) if s in installed), None)
    if not family:
        raise RuntimeError("Install a Chinese font such as Noto Sans CJK.")
    plt.rcParams.update({
        "font.family": family, "axes.unicode_minus": False, "pdf.fonttype": 42,
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })


class Canvas:
    """Top-left logical coordinates, independent of export resolution."""

    def __init__(self, height):
        self.fig = plt.figure(figsize=(WIDTH / 96, height / 96))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set(xlim=(0, WIDTH), ylim=(height, 0))
        self.ax.set_axis_off()

    def text(self, x, y, label, size=14, color=INK, bold=False, align="left"):
        self.ax.text(x, y, label, ha=align, va="center", fontsize=size,
                     color=color, fontweight="bold" if bold else "normal", zorder=7)

    def center(self, x, y, label, size=14, color=INK, bold=False):
        self.text(x, y, label, size, color, bold, "center")

    def box(self, x, y, w, h, face, edge="none", radius=10):
        self.ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor=face, edgecolor=edge, linewidth=1, zorder=0,
        ))

    def line(self, x1, y1, x2, y2, color=LIGHT, lw=1):
        self.ax.plot([x1, x2], [y1, y2], color=color, lw=lw,
                     solid_capstyle="round", zorder=2)

    def arrow(self, x1, y1, x2, y2, color=MUTED):
        self.ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
            linewidth=1.35, shrinkA=0, shrinkB=0, color=color, zorder=4,
        ))

    def marker(self, x, y, color, size=8):
        self.ax.plot(x, y, marker={PRE: "o", RANDOM: "D", RAW: "s"}[color],
                     ms=size, mec="white", mew=0.8, mfc=color, zorder=6)

    def save(self, out, name):
        for ext in ("png", "pdf"):
            self.fig.savefig(out / f"{name}.{ext}", dpi=168, bbox_inches=None)
        plt.close(self.fig)


def pipeline(c, y, items, face, accent):
    """Four connected processing steps."""
    for col, (title, description) in enumerate(items):
        x = 32 + col * 311
        c.box(x, y, 283, 85, face)
        c.center(x + 141.5, y + 27, title, 14.5, accent, True)
        c.center(x + 141.5, y + 59, description, 13.3)
        if col < 3:
            c.arrow(x + 286, y + 42, x + 307, y + 42, accent)


def architecture(out):
    c = Canvas(914)
    c.text(32, 39, "从 4 秒腕部信号到 400 个相位预测", 23, INK, True)
    c.text(32, 82, "六轴含三轴加速度和三轴角速度。维度按时间步 × 通道数表示。", 14, MUTED)
    c.text(1248, 40, "入水  /  拉桨  /  出水  /  回桨", 15, BLUE, True, "right")
    c.line(32, 112, 1248, 112)
    c.text(32, 142, "原始六轴基线 E0", 16.5, INK, True)
    c.text(1248, 142, "输入卷积与时序网络一起训练", 13.5, MUTED, False, "right")
    pipeline(c, 169, [
        ("六轴 100 Hz   ·   400 × 6", "用训练折统计量标准化"),
        ("一维卷积   ·   核长 7", "6 通道 → 64 通道"),
        ("4 个残差 TCN 块", "每块两次核长 5 的卷积"),
        ("1 × 1 卷积", "逐点输出   400 × 4"),
    ], "#F0F3F6", RAW)
    c.text(32, 291, "三种冻结编码器与对应的对照组", 16.5, INK, True)
    c.text(1248, 291, "使用预训练权重或随机初始化的权重，训练时都保持固定", 13.5, MUTED, False, "right")

    branches = [
        ("SLIP", "六轴 100 Hz   ·   400 × 6",
         "每 8 点组成一个时间块", "Transformer 第 4、8 或 12 块",
         "50 × 768", "S4 / S8 / S12", "末层 APRETRAIN"),
        ("LIMU-BERT", "六轴 20 Hz   ·   80 × 6",
         "输入映射到 72 维", "共享 Transformer 模块迭代一次",
         "80 × 72", "L3", "L4"),
        ("Oxford HARNet5", "三轴加速度 30 Hz   ·   120 × 3",
         "首段卷积与 2 个残差块", "抗混叠滤波后按 2 倍下采样",
         "60 × 64", "H1", "H2"),
    ]
    for col, (title, inp, first, second, shape, pre, rand) in enumerate(branches):
        x = 32 + 412 * col
        cx = x + 196
        c.box(x, 320, 392, 278, "white", LIGHT, 12)
        c.center(cx, 350, title, 17, INK, True)
        c.center(cx, 384, inp, 14, MUTED)
        c.box(x + 12, 411, 368, 108, GREEN)
        c.center(cx, 435, first, 14, PRE)
        c.center(cx, 464, second, 14, PRE)
        c.center(cx, 496, shape, 15, PRE, True)
        for row, (label, code, color) in enumerate([
            ("预训练", pre, PRE), ("随机冻结", rand, RANDOM)
        ]):
            yy = 543 + 32 * row
            c.marker(x + 30, yy, color)
            c.text(x + 49, yy, label, 13.6, color, True)
            c.text(x + 368, yy, code, 13.8, INK, True, "right")
        c.arrow(cx, 600, cx, 626, BLUE)

    c.box(32, 630, 1216, 54, PALE)
    c.text(52, 656, "统一时序头", 15, BLUE, True)
    c.text(1219, 656, "L0 直接输入 20 Hz 六轴，H0 直接输入 30 Hz 三轴加速度。两组都跳过编码器。", 13.7, INK, False, "right")
    pipeline(c, 699, [
        ("按时间中心对齐", "50 个位置，保留通道数"),
        ("LayerNorm 与 1 × 1 卷积", "映射至 50 × 256"),
        ("4 个残差 TCN 块", "每块两次核长 3 的卷积"),
        ("1 × 1 卷积与线性插值", "50 × 4 → 400 × 4"),
    ], PALE, BLUE)
    c.text(32, 818, "两种 TCN 的膨胀率都依次为 1、2、4、8。每组单独训练，编码器的输出通道数决定第一层投影的输入维度。", 13.5, MUTED)
    c.line(32, 846, 1248, 846)
    c.text(32, 879, "E2 与 S12 均取 SLIP 第 12 块，分别来自阶段 028 和 071。", 12.8, MUTED)
    c.text(1248, 879, COPYRIGHT, 11.5, MUTED, False, "right")
    c.save(out, "architecture")


def read_rows(summary, history):
    """Use all rows of the new summary. Supplement missing historical IDs only."""
    wanted = {(s, k) for _, group in GROUPS for s, k, _, _ in group}
    found = {}
    for file in (summary, history):
        if file == history and wanted == set(found):
            break
        with file.open(encoding="utf-8-sig", newline="") as src:
            seen = set()
            for row in csv.DictReader(src):
                exp = row["experiment"].strip().replace("A-PRETRAIN", "APRETRAIN")
                key = (row["stage"].strip().zfill(3), exp)
                if key not in wanted:
                    continue
                if key in seen:
                    raise ValueError(f"Duplicate row {key} in {file}")
                seen.add(key)
                if key in found:
                    continue
                if int(row["seeds"]) != 3 or int(row["folds"]) != 4:
                    raise ValueError(f"Expected three seeds and four folds for {key}")
                values = tuple(float(row[k]) for k in (
                    "macro_mean", "macro_sd", "seg25_mean", "boundary200_mean"
                ))
                if not all(math.isfinite(v) and 0 <= v <= 100 for v in values):
                    raise ValueError(f"Invalid percentage or missing result for {key}")
                found[key] = values
    if set(found) != wanted:
        raise ValueError(f"Missing stage and experiment pairs: {sorted(wanted-set(found))}")
    return found


def results(out, data):
    c = Canvas(946)
    c.text(32, 39, "四相位识别效果与预训练收益", 23, INK, True)
    c.text(32, 84, "四折嵌套留一验证   /   全量标签   /   三个随机种子   /   F1 单位为 %", 14, MUTED)
    for x, label, color in [(804, "原始信号", RAW), (964, "随机冻结", RANDOM), (1125, "预训练冻结", PRE)]:
        c.marker(x, 43, color, 9)
        c.text(x + 16, 42, label, 13.5, color, True)
    c.box(32, 114, 1216, 57, "#EAF1F6")
    for x, title in [(49, "模型"), (210, "方法与特征")]:
        c.text(x, 142, title, 13.6, INK, True)
    for x, title in [
        (390, "阶段"), (614, "点级 Macro-F1"), (899, "均值 ± 标准差"),
        (1052, "段级 F1"), (1185, "边界 F1"),
    ]:
        c.center(x, 142, title, 13.6, INK, True)

    first, last = 451, 777
    left = math.floor((min(m - sd for m, sd, _, _ in data.values()) - 0.75) / 5) * 5
    right = math.ceil((max(m + sd for m, sd, _, _ in data.values()) + 0.75) / 5) * 5
    step = 5 if right - left <= 35 else 10

    def xpos(value):
        return first + (last - first) * (value - left) / (right - left)

    c.center(1052, 189, "IoU ≥ 25%", 12, MUTED)
    c.center(1185, 189, "容差 200 ms", 12, MUTED)
    yy, spacing = 226, 43
    bottom = yy + (len(data) - 1) * spacing + 3 * 14 + spacing / 2
    for number in range(left, right + 1, step):
        xx = xpos(number)
        c.center(xx, 189, str(number), 12.2, MUTED)
        c.line(xx, 207, xx, bottom, LIGHT, 0.8)
    c.line(1000, 208, 1000, bottom, LIGHT, 0.8)
    c.line(1112, 208, 1112, bottom, LIGHT, 0.8)
    for idx, (name, group) in enumerate(GROUPS):
        if idx:
            c.line(32, yy - spacing / 2 - 7, 1248, yy - spacing / 2 - 7)
        c.text(49, yy + (len(group) - 1) * spacing / 2, name, 14.4, INK, True)
        for stage, method, label, color in group:
            mean, sd, seg, bound = data[(stage, method)]
            c.text(210, yy, label, 13.5, color, color == PRE)
            c.center(390, yy, stage, 13, MUTED)
            x1, x2 = xpos(mean - sd), xpos(mean + sd)
            c.line(x1, yy, x2, yy, color, 1.8)
            for xx in [x1, x2]:
                c.line(xx, yy - 5, xx, yy + 5, color, 1.35)
            c.marker(xpos(mean), yy, color, 9)
            c.center(899, yy, f"{mean:.2f} ± {sd:.2f}", 14.1, INK, color == PRE)
            c.center(1052, yy, f"{seg:.2f}", 14.1)
            c.center(1185, yy, f"{bound:.2f}", 14.1)
            yy += spacing
        yy += 14

    c.box(32, 779, 1216, 59, GREEN)
    c.text(48, 808, "预训练减随机冻结   ·   Macro-F1 差值（百分点）", 13.8, PRE, True)
    for x, title, pre, rand in [
        (633, "SLIP", ("028", "E2"), ("028", "APRETRAIN")),
        (868, "LIMU-BERT", ("071", "L3"), ("076", "L4")),
        (1126, "HARNet5", ("076", "H1"), ("076", "H2")),
    ]:
        gain = data[pre][0] - data[rand][0]
        c.center(x, 808, f"{title}   {gain:+.2f}", 14.4, PRE if gain >= 0 else RANDOM, True)
    c.text(32, 865, "横线为三个种子的样本标准差。E2 和 S12 是相同深度的两次提取，SLIP 的权重差值用 028 阶段的 E2 与随机末层比较。", 12.9, MUTED)
    c.text(32, 898, "各方案的采样率和传感器通道不同。L3 和 L4 来自不同阶段。", 12.9, MUTED)
    c.text(1248, 898, COPYRIGHT, 11.5, MUTED, False, "right")
    c.save(out, "results")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--history", type=Path, default=HISTORY)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--architecture-only", action="store_true")
    mode.add_argument("--results-only", action="store_true")
    args = parser.parse_args()
    fonts()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.results_only:
        architecture(args.out)
    if not args.architecture_only:
        data = read_rows(args.summary or args.out / "summary.csv", args.history)
        results(args.out, data)


if __name__ == "__main__":
    main()
