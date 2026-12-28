import csv, json
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def draw(out):
    rows = list(csv.DictReader((out / "metrics.csv").open()))
    m = json.loads((out / "metrics.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), layout="constrained")
    for k in ("train_loss", "val_loss"):
        axes[0].plot(
            [int(r["epoch"]) for r in rows], [float(r[k]) for r in rows], label=k
        )
    axes[0].set(xlabel="Epoch", ylabel="Weighted cross entropy")
    axes[0].legend()
    axes[1].plot(
        [int(r["epoch"]) for r in rows], [float(r["macro_f1"]) * 100 for r in rows]
    )
    axes[1].axvline(m["best_epoch"], ls="--", color="grey")
    axes[1].set(xlabel="Epoch", ylabel="Validation Macro-F1 (%)")
    fig.suptitle(m["branch"] + " | Li validation | seed " + str(m["seed"]))
    fig.savefig(out / "figures/history.pdf")
    plt.close(fig)
