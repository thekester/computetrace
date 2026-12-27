"""Paired changes on disjoint validation samples, with the original block for comparison."""
import argparse
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from computetrace.study import read_csv

SERIES = (
    ("block_0", "full", "Original block", "#60687a"),
    ("additional", "full", "Four additional blocks", "#006e77"),
    ("additional", "exclude_windows", "Additional, overlap removed", "#b4411e"),
)


def plot(root):
    output = root / "validation.png"
    if output.exists():
        raise FileExistsError(output)
    pairs = read_csv(root / "pairs.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7))
    for ax, metric, title in zip(axes, ("nll_delta", "combined_log10_delta"),
                                 ("Validation loss  ·  nats per target", "Estimated presentations  ·  loss + weights"),
                                 strict=True):
        ax.set_title(title, fontsize=11, loc="left", pad=12, weight="bold", color="#18273a")
        ax.axhline(0, color="#546373", lw=1, ls="--")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        for i, k in enumerate(("2", "5", "10")):
            for j, (sample, mask, _, color) in enumerate(SERIES):
                group = [r for r in pairs if (r["sample"], r["mask"], r["passes"]) == (sample, mask, k)]
                if len({r["seed"] for r in group}) != 5 or len(group) != 5:
                    raise ValueError("Expected five matched pairs")
                values = [float(r[metric]) for r in sorted(group, key=lambda r: r["seed"])]
                x = i + .24 * (j - 1)
                def transform(value):
                    return 10**value - 1 if metric == "combined_log10_delta" else value
                ax.scatter([x + .036 * (s - 2) for s in range(5)], list(map(transform, values)),
                           s=27, c=color, alpha=.68, edgecolors="white", lw=.6, zorder=3)
                ax.hlines(transform(mean(values)), x - .093, x + .093, color=color, lw=2.3, zorder=4)
        ax.set_xticks(range(3), ["2 passes", "5 passes", "10 passes"])
        ax.set_xlim(-.48, 2.48)
        ax.margins(y=.12)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.legend(handles=[Line2D([], [], lw=2, marker="o", color=c, label=name) for _, _, name, c in SERIES],
               loc="upper center", ncol=3, frameon=False, fontsize=10)
    fig.text(.5, .04, "Each dot compares one seed with its single pass. Bars show mean loss changes and geometric mean ratios.",
             ha="center", color="#424d5f", fontsize=9.5)
    fig.subplots_adjust(left=.085, right=.985, bottom=.18, top=.78, wspace=.23)
    fig.savefig(output, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    plot(parser.parse_args().root)
