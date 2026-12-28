"""Plot the verified development split only. No torch or sample loading."""
import csv, sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def main(root):
    rows = list(csv.DictReader((root / "validation.csv").open()))
    assert [r["layer"] for r in rows] == [f"S{i}" for i in range(13)]

    def col(k):
        return np.array([float(r[k]) for r in rows])

    x = np.arange(13)
    font = font_manager.FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    family = font.get_name()
    dark = "#182F48"
    teal = "#007970"
    orange = "#B75328"
    muted = "#526375"
    grid = "#DDE4E8"
    plt.rcParams.update(
        {
            "font.family": [family, "DejaVu Sans"],
            "text.color": dark,
            "axes.labelcolor": dark,
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(12.6, 8.0))
    gs = fig.add_gridspec(
        2,
        2,
        left=0.068,
        right=0.963,
        top=0.803,
        bottom=0.13,
        height_ratios=[1.32, 1],
        hspace=0.57,
        wspace=0.17,
    )
    a, b, c = (
        fig.add_subplot(gs[0, :]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
    )
    for ax in (a, b, c):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_xlim(-0.48, 12.48)
        ax.set_xticks(x, [f"S{i}" for i in x])
        ax.tick_params(length=0, pad=6, labelsize=10 if ax == a else 9, colors=muted)

    def title(ax, text):
        ax.set_title(
            text, fontsize=13, loc="left", pad=12, color=dark, fontweight="bold"
        )

    def line(ax, y, color, label=None):
        ax.plot(
            x,
            y,
            lw=2.15,
            c=color,
            marker="o",
            markersize=5.8 if ax == a else 4.8,
            label=label,
        )

    fig.text(0.05, 0.932, "SLIP 传感器编码器的逐层表现", fontsize=21, fontweight="bold")
    fig.text(
        0.05,
        0.886,
        "乙、丙训练   /   丁验证   /   17,600 个有效点   /   seed 42   /   各层按验证 Macro-F1 独立选轮",
        fontsize=11.5,
        color=muted,
    )
    macro = col("macro")
    best = macro.argmax()
    title(a, "点级 Macro-F1（%）")
    a.axhline(macro[-1], ls=(0, (4, 4)), lw=1.15, c="#849198")
    line(a, macro, teal)
    a.set_ylim(min(macro) - 2.0, max(macro) + 2.6)
    a.scatter([best], [macro[best]], s=88, color=orange, zorder=4)
    for i, v in enumerate(macro):
        a.annotate(
            f"{v:.2f}",
            (i, v),
            textcoords="offset points",
            xytext=(-14 if i == 0 else 0, 10),
            fontsize=11,
            ha="center",
            color=orange if i == best else dark,
            fontweight="bold" if i == best else "normal",
        )
    title(b, "入水与出水 F1（%）")
    line(b, col("entry_catch"), teal, "入水")
    line(b, col("exit_release"), orange, "出水")
    b.legend(
        frameon=False,
        ncol=2,
        loc="lower right",
        bbox_to_anchor=(1.03, 1.005),
        fontsize=10,
    )
    title(c, "边界与段级 F1（%）")
    line(c, col("boundary200"), teal, "边界 200 ms")
    line(c, col("seg25"), orange, "段级 @25")
    c.legend(
        frameon=False,
        ncol=2,
        loc="lower right",
        bbox_to_anchor=(1.04, 1.005),
        fontsize=10,
    )
    for ax in (b, c):
        ax.margins(y=0.16)
    fig.text(
        0.05,
        0.052,
        "S0 为分块嵌入，S1 至 S12 为相应模块的输出。虚线为 S12 分数。全部结果来自同一开发拆分，未作外层测试。",
        fontsize=10.5,
        color=muted,
    )
    for ext in ["pdf", "png"]:
        fig.savefig(root / ("scan." + ext), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
