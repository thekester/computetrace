"""Publication plots for checkpoint trends, transfer and ablations."""

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ("#006b83", "#65388e", "#a84f14", "#247047")


def finish(fig, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def learning_curves(folder: Path, rows: list[dict]) -> None:
    groups = defaultdict(list)
    for row in rows:
        if row["family"] in {"pythia", "datadecide"}:
            groups[(row["family"], row["trajectory"])].append(row)
    signals = {
        "weight_rms": "Block matrix RMS",
        "wiki_bits_per_byte": "WikiText loss (bits/byte)",
        "wiki_entropy_nats": "Predictive entropy (nats/token)",
    }
    fig, grid = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    for axes, family in zip(grid, ("pythia", "datadecide"), strict=True):
        for axis, (signal, label) in zip(axes, signals.items(), strict=True):
            for idx, ((name, trajectory), group) in enumerate(
                (item for item in groups.items() if item[0][0] == family)
            ):
                group = sorted(group, key=lambda row: int(row["step"]))
                x = [int(row["train_tokens"]) for row in group]
                y = [float(row[signal]) for row in group]
                axis.plot(x, y, marker="o", markersize=3, color=COLORS[idx % len(COLORS)], label=trajectory)
            axis.set_xscale("log")
            axis.set_xlabel("Reference training tokens")
            axis.set_ylabel(label)
        if axes[0].lines:
            axes[0].legend(frameon=False, loc="best", fontsize=8)
    fig.suptitle("Learning signals along open-checkpoint trajectories")
    finish(fig, folder, "learning_curves")


def estimates(folder: Path, predictions: list[dict]) -> None:
    scopes = (
        ("pythia_size_holdout", "Pythia size holdout"),
        ("transfer_full", "Transfer from primary Pythia checkpoints"),
        ("transfer_early", "Transfer with early Pythia calibration"),
    )
    active = [(name, title) for name, title in scopes if any(row["protocol"] == name for row in predictions)]
    if not active:
        return
    fig, grid = plt.subplots(1, len(active), figsize=(4.2 * len(active), 4.5), squeeze=False, layout="constrained")
    for axis, (protocol, title) in zip(grid[0], active, strict=True):
        observed = []
        estimated = []
        for label, marker, color in (("loss", "o", COLORS[0]), ("loss+weights", "^", COLORS[2])):
            subset = [row for row in predictions if row["protocol"] == protocol
                      and row["method"] == "ridge" and row["signals"] == label]
            x = [row["tokens"] for row in subset]
            y = [row["predicted_tokens"] for row in subset]
            observed.extend(x)
            estimated.extend(y)
            axis.scatter(x, y, alpha=0.68, s=22, marker=marker, color=color, label=label, zorder=3)
        reference = np.geomspace(min(observed) / 1.15, max(observed) * 1.15, 80)
        axis.fill_between(reference, 0.7 * reference, 1.3 * reference, color="#e6ecef", label="±30%")
        axis.plot(reference, reference, color="#546371", linewidth=0.8)
        axis.set(xscale="log", yscale="log", xlim=(reference[0], reference[-1]),
                 ylim=(min(0.7 * reference[0], min(estimated) / 1.15),
                       max(1.3 * reference[-1], max(estimated) * 1.15)),
                 xlabel="Reference training tokens", title=title)
    grid[0, 0].set_ylabel("Estimated training tokens")
    grid[0, 0].legend(frameon=False, fontsize=8)
    finish(fig, folder, "predictions")


def ablations(folder: Path, summary: list[dict]) -> None:
    scopes = (
        ("pythia_size_holdout", "Pythia size holdout"),
        ("datadecide_size_holdout", "DataDecide size holdout"),
        ("transfer_full", "Transfer, primary source"),
        ("transfer_early", "Transfer, early source"),
    )
    signals = ("none", "size", "loss", "weights", "loss+weights", "size+loss", "size+loss+weights")
    fig, axis = plt.subplots(figsize=(11, 4.8), layout="constrained")
    x = np.arange(len(signals))
    for index, (protocol, label) in enumerate(scopes):
        values = {row["signals"]: row["log10_mae"] for row in summary
                  if row["protocol"] == protocol and row["scope"] == "all"
                  and row["method"] in {"ridge", "median"}}
        if values:
            axis.bar(x + (index - 1.5) * 0.18, [values[name] for name in signals],
                     width=0.17, color=COLORS[index], label=label)
    axis.set_xticks(x, ("Median", "Size", "Loss", "Weights", "Loss + weights", "Size + loss", "All signals"))
    axis.set_ylabel("MAE on log₁₀ training tokens")
    axis.set_title("Ridge ablations and training-median baseline")
    axis.legend(frameon=False, fontsize=8)
    finish(fig, folder, "ablations")


def layer_profiles(folder: Path, layers: list[dict]) -> None:
    models = defaultdict(lambda: defaultdict(list))
    for row in layers:
        if row["family"] == "pythia" and row["role"] == "primary":
            models[row["trajectory"]][int(row["step"])].append(row)
    if not models:
        return
    fig, grid = plt.subplots(1, len(models), figsize=(3 * len(models), 3.5), squeeze=False,
                            layout="constrained")
    for axis, (trajectory, checkpoints) in zip(grid[0], models.items(), strict=True):
        first, last = min(checkpoints), max(checkpoints)
        for step, color in zip(dict.fromkeys((first, last)), COLORS, strict=False):
            group = sorted(checkpoints[step], key=lambda row: int(row["layer"]))
            axis.plot([int(row["layer"]) + 1 for row in group], [float(row["rms"]) for row in group],
                      marker="o", markersize=3.5, color=color, label=f"Step {step:,}")
        axis.set(xlabel="Transformer block", title=trajectory)
        axis.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    grid[0, 0].set_ylabel("Mean matrix RMS")
    grid[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Pythia layer profiles at the first and last primary checkpoints")
    finish(fig, folder, "layer_profiles")


def write_plots(output: Path, rows: list[dict], predictions: list[dict], summary: list[dict], layers: list[dict]) -> None:
    folder = output / "figures"
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.2, "axes.axisbelow": True}):
        learning_curves(folder, rows)
        estimates(folder, predictions)
        ablations(folder, summary)
        layer_profiles(folder, layers)
