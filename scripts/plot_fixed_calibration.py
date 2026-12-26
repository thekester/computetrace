"""Rebuild the paired standard Pythia comparison from its trajectory bootstrap table."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from computetrace.study import read_csv


def plot(path):
    rows = read_csv(path / "paired_summary.csv")
    effects = {(r["comparison"], r["metric"]): r for r in rows
               if r["baseline"] == "weights" and r["candidate"] == "loss+weights"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout="constrained")
    labels = []
    for i, (count, support) in enumerate([(6, "shared"), (5, "shared"), (5, "unseen"), (3, "shared"), (3, "unseen")]):
        labels.append(f"{count} durations   ·   {support}")
        for ax, metric, scale in zip(axes, ("absolute_log10_error_reduction", "within_30_gain"), (1., 100.), strict=True):
            r = effects[f"{count}_steps_{support}", metric]
            low, value, high = (scale * float(r[k]) for k in ("ci_low", "estimate", "ci_high"))
            color = "#006c73" if support == "shared" else "#ae4824"
            ax.plot([low, high], [i, i], color=color, linewidth=2)
            ax.scatter(value, i, s=60, marker="o" if support == "shared" else "D",
                       color=color, edgecolor="white", linewidth=.9, zorder=3)
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].set_ylim(len(labels)-.5, -.5)
    for ax, title, xlabel in zip(axes, ("A   Reduction in absolute error", "B   Gain within ±30%"),
                                  ("Mean change in log₁₀ tokens", "Percentage points"), strict=True):
        ax.set_title(title, fontsize=12, weight="bold", loc="left", pad=12)
        ax.set_xlabel(xlabel)
        ax.axvline(0, color="#465569", linewidth=1)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dde3e9", linewidth=.7)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        for y in (.5, 2.5):
            ax.axhline(y, color="#dde3e9", linewidth=.8)
    fig.suptitle("Adding loss to weight statistics on standard Pythia", fontsize=15, weight="bold", x=.01, ha="left")
    output = path / "figures"
    output.mkdir(exist_ok=False)
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"paired-gains.{suffix}", dpi=240, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    plot(parser.parse_args().root)
