"""Plot only verified numeric outputs; never load model or source signals."""
import csv, sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def plot(folder):
    with (folder / "validation.csv").open() as f:
        data = {r["branch"]: r for r in csv.DictReader(f)}
    keys = ["B1", "L0", "L3", "L4", "L5", "L6", "L1", "L2"]
    names = [
        "SLIP",
        "Raw 20 Hz",
        "1   UCI",
        "1   Random",
        "2   UCI",
        "2   Random",
        "4   UCI",
        "4   Random",
    ]
    colors = ["#506177", "#506177"] + ["#006c70", "#b95a22"] * 3
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(11, 5.2), sharey=True)
    fig.subplots_adjust(left=0.17, right=0.985, top=0.74, bottom=0.17, wspace=0.12)
    fig.text(
        0.032,
        0.922,
        "LIMU-BERT   /   Frozen feature depth",
        weight="bold",
        size=17,
        color="#172f47",
    )
    fig.text(
        0.032,
        0.858,
        "Chen + Hu training    •    Li validation    •    Seed 42    •    17,600 scored points",
        color="#506177",
    )
    for ax, (metric, title, limit) in zip(
        axes,
        [
            ("macro", "Macro-F1 (%)", 100),
            ("boundary200", "Boundary F1 at 200 ms (%)", 100),
            ("feature_reverse_pct", "Training predictions changed (%)", 80),
        ],
    ):
        ax.set_title(title, loc="left", size=10, weight="bold", pad=10, color="#172f47")
        ax.set_xlim(-2, limit + 15)
        ax.set_xticks(range(0, limit + 1, 20))
        ax.set_ylim(7.6, -0.6)
        ax.set_yticks(range(8), [k + "   " + n for k, n in zip(keys, names)])
        ax.tick_params(length=0, pad=5, labelcolor="#33465b")
        ax.grid(axis="x", color="#e8edf1", lw=0.8)
        for j in [1.5, 3.5, 5.5]:
            ax.axhline(j, color="#dbe1e7", lw=0.8)
        for j, b in enumerate(keys):
            v = float(data[b][metric])
            ax.plot([0, v], [j, j], lw=2.6, color=colors[j], alpha=0.48)
            ax.scatter([v], [j], s=33, color=colors[j], zorder=3)
            label = f"{v:.2f}" if not 0 < v < 0.01 else f"{v:.4f}"
            ax.text(
                v + 3, j, label, va="center", fontsize=9, color=colors[j], weight="bold"
            )
    fig.text(
        0.032,
        0.037,
        "Depth counts shared block iterations. Right panel reverses the 50 feature steps on training windows only (72,400 positions).",
        fontsize=9,
        color="#506177",
    )
    for ext in ["pdf", "png"]:
        fig.savefig(folder / ("depth." + ext), dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
