"""Build the manuscript's vector figures directly from the released tables."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
TEMPORAL = RESULTS / "temporal-generalization"
OUT = HERE / "figures"
INK, BLUE, ORANGE, TEAL, GRID = "#172532", "#245488", "#ad4318", "#006e64", "#d4dbe1"
mpl.rcParams.update({
    "font.size": 8, "font.family": "DejaVu Sans", "axes.labelsize": 8, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42, "axes.axisbelow": True,
    "axes.titlesize": 8.5, "axes.titleweight": "bold", "legend.frameon": False,
})


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / (name + ".pdf"), metadata={"CreationDate": None, "Creator": "ComputeTrace"})
    plt.close(fig)


def timeline():
    data = [r for r in read(TEMPORAL / "membership.csv")
            if r["protocol"] == "diagnostic" and r["target"] == "1m-seed101"]
    sets = []
    for arm in ("restricted", "late"):
        source = [r for r in data if r["schedule"] == arm and r["trajectory"] == "1m-seed102"]
        sets.append({int(r["tokens"]) // 4096 for r in source})
    test = [int(r["tokens"]) // 4096 for r in data if r["split"] == "test" and r["schedule"] == "restricted"]
    assert len(sets[0]) == len(sets[1]) == 12 and len(test) == 3
    fig, ax = plt.subplots(figsize=(5.53, 1.49))
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.axvspan(1000, 2400, color="#f0f3f5")
    ax.axvline(1000, color=INK, ls="--", lw=.85)
    for i, selected in enumerate(sets):
        y = 2 - i
        ax.hlines(y, 38, 2200, color=GRID, lw=.7)
        for t in sorted(selected):
            shared = t in sets[1 - i]
            ax.plot(t, y, marker="|" if shared else ("v", "^")[i], markersize=8 if shared else 5,
                    markeredgewidth=1.5 if shared else .7, color=INK if shared else (ORANGE, BLUE)[i])
    ax.hlines(0, 38, 2200, color=GRID, lw=.7)
    ax.scatter(test, np.zeros(len(test)), s=21, marker="D", color=TEAL, zorder=4)
    ax.text(1070, 2.45, "After step 1,000", fontsize=7.2, va="center")
    ax.set(yticks=[0, 1, 2], yticklabels=["Held-out run", "Shifted", "Early"],
           xlim=(35, 2400), ylim=(-.45, 2.75), xlabel="Optimizer step (log scale)")
    ax.set_xticks([50, 100, 200, 500, 1000, 2000], ["50", "100", "200", "500", "1,000", "2,000"])
    fig.subplots_adjust(left=.165, right=.985, bottom=.31, top=.97)
    save(fig, "schedule")


def errors():
    rows = [r for r in read(TEMPORAL / "predictions.csv") if r["protocol"] == "diagnostic"
            and r["method"] == "ridge" and r["signals"] == "weights"]
    fig, axes = plt.subplots(1, 3, figsize=(5.53, 2.42), sharey=True)
    for ax, size in zip(axes, ("1m", "5m", "10m"), strict=True):
        ax.set_yscale("log")
        ax.axhspan(.7, 1.3, color="#dcebe7")
        ax.axhline(1, color=TEAL, lw=.7)
        ax.grid(axis="y", color=GRID, lw=.45)
        for arm, color, marker in (("restricted", ORANGE, "o"), ("late", BLUE, "^")):
            group = [r for r in rows if r["schedule"] == arm and r["size"] == size]
            assert len(group) == (15 if size == "5m" else 16)
            ax.scatter([int(r["tokens"]) / 1e6 for r in group],
                       [10**float(r["signed_log10_error"]) for r in group],
                       s=18, edgecolors="white", linewidths=.35, color=color, marker=marker, zorder=3)
        ax.set(xlim=(3.9, 10.1), ylim=(.01, 150), xticks=[4, 6, 8, 10])
        ax.set_yticks([.01, .1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
        ax.tick_params(which="minor", length=0)
        ax.set_title(size.upper() + " parameters", pad=5)
    axes[0].set_ylabel("Estimate / actual count")
    fig.legend(handles=[Line2D([], [], color=c, marker=m, ls="", ms=4.5, label=t)
                        for c, m, t in [(ORANGE, "o", "Early calibration"), (BLUE, "^", "Shifted calibration")]],
               loc="upper center", ncol=2, handletextpad=.1, borderaxespad=0)
    fig.supxlabel("Actual training token positions (millions)", y=.013, fontsize=8)
    fig.subplots_adjust(left=.13, right=.985, bottom=.22, top=.75, wspace=.23)
    save(fig, "errors")


def validation():
    rows = [r for r in read(RESULTS / "repetition-validation" / "pairs.csv") if r["passes"] == "5"]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(5.53, 2.32))
    order = [f"block_{i}" for i in range(5)] + ["additional"]
    labels = ["Original", "Block 1", "Block 2", "Block 3", "Block 4", "Pooled"]
    for ax, (metric, title) in zip(axes, [("nll_delta", "Loss difference (nats)"),
                                          ("combined_log10_delta", "Estimated count change")], strict=True):
        ax.axvline(0, lw=.85, color=INK)
        ax.axhspan(4.5, 5.5, color="#edf2f5")
        ax.grid(axis="x", color=GRID, lw=.45)
        for i, block in enumerate(order):
            for mask, color, dy, marker in [("full", BLUE, -.14, "o"), ("exclude_windows", ORANGE, .14, "s")]:
                values = [float(r[metric]) for r in rows if r["sample"] == block and r["mask"] == mask]
                assert len(values) == 5
                x = np.array([min(values), mean(values), max(values)])
                if metric != "nll_delta":
                    x = (10**x - 1) * 100
                ax.hlines(i + dy, x[0], x[2], lw=1.05, color=color)
                ax.scatter(x[1], i + dy, marker=marker, s=12, color=color, zorder=4)
        ax.set_title(title, pad=5)
        ax.set_yticks(range(6), labels)
        ax.set_ylim(5.55, -.55)
    axes[0].set_xticks([-.08, -.04, 0, .04, .08, .12], ["−.08", "−.04", "0", ".04", ".08", ".12"])
    axes[1].set_xticks([-15, -10, -5, 0, 5], ["−15%", "−10%", "−5%", "0", "5%"])
    fig.legend(handles=[Line2D([], [], color=c, marker=m, ms=4, lw=1, label=t) for c, m, t in [
        (BLUE, "o", "All windows"), (ORANGE, "s", "After overlap filtering")]],
        loc="upper center", ncol=2, borderaxespad=0)
    fig.subplots_adjust(left=.14, right=.988, top=.76, bottom=.14, wspace=.19)
    save(fig, "validation")


if __name__ == "__main__":
    timeline()
    errors()
    validation()
