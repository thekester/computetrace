"""Endpoint estimates in millions, showing every seed and both reference counts."""
import argparse
from pathlib import Path
from statistics import geometric_mean

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from computetrace.study import read_csv

PANELS = ("loss", "weights", "loss+weights")
PASSES = (1, 2, 5, 10)


def plot(root):
    endpoint = [r for r in read_csv(root / "predictions.csv") if r["step"] == "2440"]
    values = {(r["signals"], int(r["seed"]), int(r["passes"])): float(r["predicted_tokens"]) / 1e6
              for r in endpoint}
    if len(endpoint) != 60 or len(values) != 60:
        raise ValueError("Expected three estimates on each of twenty endpoints")
    for suffix in ("pdf", "png"):
        if (root / f"endpoints.{suffix}").exists():
            raise FileExistsError("Choose a fresh figure destination")
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(11, 4.8))
    budget = 9994240 / 1e6
    top = max(max(values.values()) * 1.1, 12)
    for ax, panel, title in zip(axes, PANELS, ("Loss", "Weights", "Loss + weights"), strict=True):
        ax.set_title(title, fontsize=12, loc="left")
        ax.axhline(budget, ls="--", lw=1.5, color="#363C47")
        ax.plot(range(4), [budget / p for p in PASSES], ls=":", lw=1.9, color="#363C47")
        means = []
        for x, k in enumerate(PASSES):
            points = [values[panel, seed, k] for seed in range(64101, 64106)]
            means.append(geometric_mean(points))
            for idx, point in enumerate(points):
                ax.scatter(x + (idx - 2) * .075, point, marker="o" if idx < 3 else "D",
                           color="#314fa0" if idx < 3 else "#b54314", s=29, zorder=4, edgecolor="white", lw=.5)
        ax.plot(range(4), means, color="#007165", lw=2, marker="_", ms=17, markeredgewidth=2.2, zorder=3)
        ax.set_xticks(range(4), [f"{k}×" for k in PASSES])
        ax.set_xlim(-.35, 3.35)
        ax.set_ylim(0, top)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.17)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Estimated presentations (millions)")
    labels = [
        dict(color="#314fa0", marker="o", ls="", label="Three pilot seeds"),
        dict(color="#b54314", marker="D", ls="", label="Two fresh seeds"),
        dict(color="#007165", lw=2, label="Geometric mean"),
        dict(color="#363C47", ls="--", label="Presentations"),
        dict(color="#363C47", ls=":", label="Source positions"),
    ]
    fig.legend(handles=[Line2D([], [], **style) for style in labels], loc="upper center", ncol=5,
               handlelength=2, columnspacing=1.45, frameon=False, fontsize=9.5)
    fig.supxlabel("Passes over the training prefix at a fixed budget of 9,994,240 targets", y=.055, fontsize=11)
    fig.subplots_adjust(left=.07, right=.985, bottom=.19, top=.8, wspace=.12)
    fig.savefig(root / "endpoints.pdf", metadata={"CreationDate": None})
    fig.savefig(root / "endpoints.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    plot(parser.parse_args().root)
