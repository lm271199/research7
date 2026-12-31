"""根据三个实验的日志重建图表，检查准确率与混淆矩阵是否一致。"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

OUT = Path("results")
LABELS = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
          "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
STYLES = {"main": ("Pretrained", "#086e75", "o"),
          "transfer": ("Pretrained", "#086e75", "o"),
          "scratch": ("Random init", "#c45129", "s")}


def load(name):
    log = np.loadtxt(OUT / f"{name}.csv", delimiter=",", skiprows=1)
    cm = np.loadtxt(OUT / f"{name}_matrix.csv", delimiter=",", dtype=int)
    assert cm.shape == (10, 10) and cm.sum() == (2000 if name == "main" else 1000)
    assert np.array_equal(log[:, 0], np.arange(1, 11)) and np.isfinite(log).all()
    assert np.isclose(cm.trace() / cm.sum(), log[-1, 3])
    return log, cm


def curves(names, filename):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for name in names:
        log, _ = load(name)
        label, color, marker = STYLES[name]
        for ax, column in zip(axes, [2, 3]):
            ax.plot(log[:, 0], log[:, column], marker=marker, color=color,
                    label=label, linewidth=2, markersize=5)
    for ax, title in zip(axes, ["Test cross-entropy", "Test accuracy"]):
        ax.set_title(title, loc="left", weight="bold", pad=12)
        ax.set(xlabel="Epoch", xticks=range(1, 11))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.22)
        if len(names) > 1:
            ax.legend(frameon=False)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    fig.savefig(OUT / filename, dpi=170)
    plt.close(fig)


def confusion():
    _, cm = load("main")
    fig, ax = plt.subplots(figsize=(7.4, 6.5), layout="constrained")
    ax.imshow(cm, cmap="Blues", vmin=0)
    for (r, c), value in np.ndenumerate(cm):
        ax.text(c, r, str(value), ha="center", va="center", fontsize=9,
                color="white" if value > .55 * cm.max() else "#19354d")
    ax.set_xticks(range(10), LABELS, rotation=40, ha="right")
    ax.set_yticks(range(10), LABELS)
    ax.set(xlabel="Predicted class", ylabel="True class")
    ax.set_title("Fashion-MNIST  /  2,000 test images  /  Epoch 10",
                 weight="bold", pad=14)
    fig.savefig(OUT / "confusion.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    curves(["main"], "main.png")
    curves(["transfer", "scratch"], "comparison.png")
    confusion()
