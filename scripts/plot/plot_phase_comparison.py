"""Draw previously saved tables, keeping individual seed and athlete results visible."""
import csv, sys
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def draw(root):
    def rows(name):
        return list(csv.DictReader((root / (name + ".csv")).open()))

    agg = rows("summary")
    names = ["S4", "S8", "S12", "L3"]
    mean = {r["experiment"]: r for r in agg}
    colors = ["#006f6d", "#34649b", "#637387", "#ba5624"]
    labels = ["SLIP S4", "SLIP S8", "SLIP S12", "LIMU-BERT L3"]
    p = rows("by_subject")
    outer = len({r["person"] for r in p}) == 4
    groups = list("甲乙丙丁") if outer else ["42", "43", "44"]
    records = p if outer else rows("aggregate_results")
    scores = {
        (r["experiment"], r["person" if outer else "seed"]): float(r["macro"])
        for r in records
    }
    family = font_manager.FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    ).get_name()
    dark = "#172f49"
    plt.rcParams.update(
        {
            "font.family": [family, "DejaVu Sans"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.unicode_minus": False,
            "text.color": dark,
            "axes.labelcolor": dark,
            "xtick.color": dark,
            "ytick.color": dark,
            "font.size": 10.5,
            "pdf.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(12.2, 6.3))
    fig.text(
        0.053, 0.91, "四人轮流留出测试" if outer else "三种子复验 · 丁验证集", size=20, weight="bold"
    )
    fig.text(
        0.053,
        0.85,
        "每个种子内四人等权平均，再计算三个种子的均值和样本标准差。丁参与过前期选层。"
        if outer
        else "乙、丙训练，丁验证。所有模型使用同一批 17,600 个有效点，分别按验证 Macro-F1 早停。",
        size=11.5,
        color="#475f75",
    )
    gs = fig.add_gridspec(
        1,
        2,
        left=0.16,
        right=0.95,
        top=0.70,
        bottom=0.22,
        wspace=0.37,
        width_ratios=[1.18, 1],
    )
    a, b = [fig.add_subplot(gs[0, i]) for i in range(2)]
    a.set_title("点级 Macro-F1（%）", loc="left", pad=17, weight="bold")
    a.set_yticks(range(4), labels)
    a.invert_yaxis()
    a.set_ylim(3.5, -0.5)
    a.grid(axis="x", color="#dce6ec")
    a.set_axisbelow(True)
    a.tick_params(length=0, pad=8)
    low = min(float(mean[n]["macro_mean"]) - float(mean[n]["macro_sd"]) for n in names)
    high = max(float(mean[n]["macro_mean"]) + float(mean[n]["macro_sd"]) for n in names)
    size = max(high - low, 2)
    a.set_xlim(low - 0.10 * size, high + 0.66 * size)
    for i, n in enumerate(names):
        m, sd = [float(mean[n][k]) for k in ["macro_mean", "macro_sd"]]
        a.errorbar(
            m,
            i,
            xerr=sd,
            color=colors[i],
            capsize=5,
            fmt="o",
            markersize=8,
            elinewidth=2.4,
        )
        a.text(
            high + 0.055 * size,
            i,
            f"{m:.2f} ± {sd:.2f}",
            va="center",
            fontsize=11,
            color=colors[i],
            weight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5),
        )
    b.set_title(
        "各测试人三种子平均 Macro-F1（%）" if outer else "各随机种子的 Macro-F1（%）",
        loc="left",
        pad=17,
        weight="bold",
    )
    arr = np.array([[scores[n, g] for g in groups] for n in names])
    b.imshow(
        arr,
        cmap="Blues",
        vmin=arr.min() - np.ptp(arr) * 0.12,
        vmax=arr.max() + np.ptp(arr) * 0.12,
        aspect="auto",
    )
    b.set_xticks(range(len(groups)), groups)
    b.set_yticks(range(4), names)
    b.tick_params(length=0, pad=9)
    for (i, j), v in np.ndenumerate(arr):
        b.text(
            j,
            i,
            f"{v:.2f}",
            ha="center",
            va="center",
            color="white" if v > arr.min() + np.ptp(arr) * 0.54 else dark,
            size=11.5,
            weight="bold",
        )
    fig.text(
        0.053, 0.077, "左图误差线为三个种子的样本标准差。L3 表示 LIMU-BERT 第一次共享模块迭代的输出。", color="#475f75"
    )
    for ext in ["png", "pdf"]:
        fig.savefig(root / ("comparison." + ext), dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
