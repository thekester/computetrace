"""Paired repetition estimates on a common scale."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from computetrace.study import read_csv

PANELS = ("loss", "weights", "loss+weights")


def plot(root):
    pairs = read_csv(root / "pairs.csv")
    summary = read_csv(root / "summary.csv")
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(10.5, 4))
    for ax, panel, color in zip(axes, PANELS, ("#007468", "#be4a16", "#354bac")):
        subset = [r for r in summary if r["signals"] == panel]
        tokens = [int(r["step"]) * 4096 / 1e6 for r in subset]
        ax.axhline(1, lw=1.3, ls="--", color="#3e4651")
        ax.plot(tokens, [10**float(r["source_contrast"]) for r in subset],
                lw=1.6, color="#3e4651", ls=":", label="Source position ratio")
        panel_rows = [r for r in pairs if r["signals"] == panel]
        for seed in sorted({r["seed"] for r in panel_rows}):
            values = [10**float(r["log10_difference"]) for r in panel_rows if r["seed"] == seed]
            ax.plot(tokens, values, lw=1.3, alpha=.42, color=color, marker=".", ms=5)
        ax.plot(tokens, [float(r["geometric_ratio"]) for r in subset], color=color, lw=2.2, marker="o", ms=4)
        ax.set_title(panel.replace("+", " + ").capitalize(), loc="left")
        ax.set_xticks([1, 3, 5, 7, 10])
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, 1.65)
        ax.grid(axis="y", alpha=.15)
    axes[0].set_ylabel("Prediction ratio (ten passes / one)")
    axes[0].annotate("Equal presentations", (3.4, 1.04), fontsize=9)
    axes[0].annotate("Source positions", (4.6, .24), fontsize=9)
    fig.supxlabel("Token presentations (millions)", y=.10, fontsize=11)
    fig.text(.5, .025, "Thin lines show paired seeds. Bold lines show geometric means.", ha="center", fontsize=9)
    fig.subplots_adjust(bottom=.24, top=.88, left=.08, right=.98, wspace=.12)
    for ext in ("pdf", "png"):
        path = root / f"repetition.{ext}"
        if path.exists():
            raise ValueError(f"Figure already exists: {path}")
        fig.savefig(path, dpi=180, metadata={"CreationDate": None} if ext == "pdf" else {})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    plot(parser.parse_args().root)
