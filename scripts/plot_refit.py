"""Plot archival sensitivity to deleting one calibration history."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(folder):
    with (folder / "comparisons.csv").open(newline="", encoding="utf-8") as file:
        scores = {(r["protocol"], r["omitted"], r["signals"]): r for r in csv.DictReader(file)
                  if r["panel"] == "pilot"}
    with (folder / "contrasts.csv").open(newline="", encoding="utf-8") as file:
        effects = {r["omitted"]: r for r in csv.DictReader(file) if r["protocol"] == "pythia_size_holdout"
                   and r["candidate"].endswith("without_kurtosis")}
    sizes = ["14M", "31M", "70M", "160M"]
    ids = ["pythia-" + s.lower() for s in sizes]
    ink, blue, red, gray = "#172D40", "#007875", "#BD491A", "#66758B"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "pdf.fonttype": 42})
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.25))
    fig.subplots_adjust(left=.085, bottom=.26, top=.73, right=.965, wspace=.34)
    fig.text(.028, .91, "How much does one Pythia trajectory change the result?", weight="bold", fontsize=15)
    for ax, title in ((a, "A   Early transfer to DataDecide"), (b, "B   Pythia size holdout")):
        ax.set_title(title, fontsize=11, loc="left", weight="bold", pad=10, color=ink)
        ax.set_yticks(range(4), sizes)
        ax.set_ylim(3.55, -.55)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DFE5EB", lw=.9)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
    a.set_ylabel("Omitted size")
    a.set_xscale("log")
    ticks = [2, 5, 10, 30, 100, 300, 1000]
    a.set_xticks(ticks, [str(v) + "×" for v in ticks])
    a.set_xlim(1.7, 2350)
    a.set_xlabel("Geometric mean error factor  ·  lower is better", labelpad=9)
    for signal, label, color, marker in (("none", "Median", gray, "s"), ("loss+weights:without_rms", "Without RMS", blue, "o"),
                                         ("loss+weights", "Loss + weights", red, "D")):
        values = [float(scores["transfer_early", name, signal]["refit_factor"]) for name in ids]
        a.scatter(values, range(4), marker=marker, s=48, c=color, label=label, zorder=3)
    b.axvline(0, color=ink, lw=1.1)
    b.set_xlim(-.2, .325)
    b.set_xticks([-.2, -.1, 0, .1, .2, .3])
    b.set_xlabel("Log₁₀ MAE reduction from dropping kurtosis", labelpad=9)
    for i, name in enumerate(ids):
        x, y = [float(effects[name][k + "_log10_mae_gain"]) for k in ("fixed", "refit")]
        b.plot([x, y], [i, i], color="#AAB6C0", lw=1.8)
        b.scatter(x, i, facecolors="white", edgecolors=gray, lw=1.6, s=48, zorder=3,
                  label="Original fits" if not i else None)
        b.scatter(y, i, c=blue, s=50, zorder=3, label="Refitted" if not i else None)
    for ax in (a, b):
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.27), ncol=3, frameon=False,
                  fontsize=9, columnspacing=1.3, handletextpad=.2)
    fig.text(.028, .028, "A   All 23 targets retained.      B   Same 18 targets per pair. Negative values favor retaining kurtosis.",
             fontsize=9, color=gray)
    for ext in ("png", "pdf"):
        with (folder / f"calibration-refit.{ext}").open("xb") as file:
            fig.savefig(file, format=ext, dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
