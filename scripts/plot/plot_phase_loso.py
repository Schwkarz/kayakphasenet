"""Read numeric metrics only. Show selection curves separately from the refit."""
import csv, sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw(p):
    rows = list(csv.DictReader((p / "metrics.csv").open()))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    for key, label in zip(
        ["甲", "乙", "丙", "丁", "refit"], ["Liu", "Chen", "Hu", "Li", "Refit"]
    ):
        q = [r for r in rows if r["fit"] == key]
        if not q:
            continue
        x = [int(r["epoch"]) for r in q]
        axes[0].plot(x, [float(r["train_loss"]) for r in q], label=label)
        if key != "refit":
            axes[1].plot(x, [100 * float(r["macro_f1"]) for r in q], label=label)
    for ax, title in zip(
        axes, ["Training cross entropy", "Inner validation Macro-F1 (%)"]
    ):
        ax.set(xlabel="Epoch", ylabel=title)
        ax.legend(title="Held out", fontsize=8)
    fig.savefig(p / "figures/history.pdf")
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
