"""Figures for the feature ablations, highlighted residual and selective prediction."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FuncFormatter, MaxNLocator

FEATURE_LABELS = {
    "wiki_bits_per_byte": "WikiText loss", "log10_parameters": "Model size",
    "weight_rms": "Block RMS", "weight_layer_rms_cv": "Layer RMS variation",
    "weight_last_first_rms": "Last/first RMS", "weight_near_zero": "Near-zero share",
    "weight_skew": "Skewness", "weight_kurtosis": "Kurtosis",
}
PROTOCOL_LABELS = {
    "pythia_size_holdout": "Pythia size", "datadecide_size_holdout": "DataDecide size",
    "transfer_full": "Primary transfer", "transfer_early": "Early transfer",
    "personal": "SLM-Tavenel", "standard_seed_holdout": "Standard Pythia seed",
    "standard_size_holdout": "Standard Pythia size", "paired_corpus_transfer": "Matched corpus",
}
POLICY_LABELS = {
    "max_abs_z": ("Maximum |z|", "#006b83", "o"),
    "nearest_neighbor": ("Nearest neighbor", "#a84f14", "s"),
    "mahalanobis": ("Mahalanobis", "#65388e", "^"),
}


def save_figure(fig, folder, name):
    for extension in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{extension}", dpi=260, bbox_inches="tight")
    plt.close(fig)


def ablation_figure(folder, rows):
    panels = ("loss+weights", "size+loss+weights")
    data = {(r["protocol"], r["comparison"], r["removed"]): r["delta_log10_mae"] for r in rows
            if r["fold"] == "pooled" and r["removal_count"] == 1 and r["comparison"] in panels}
    protocols = [name for name in PROTOCOL_LABELS if any(key[0] == name for key in data)]
    if not protocols:
        return
    limit = max(0.01, max(abs(value) for value in data.values()))
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    features = list(FEATURE_LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(max(8.7, 1.06 * len(protocols) * 2), 5.2), layout="constrained")
    for axis, panel in zip(axes, panels, strict=True):
        matrix = np.array([[data.get((protocol, panel, name), np.nan) for protocol in protocols] for name in features])
        heat = axis.imshow(matrix, cmap="RdBu_r", norm=norm, aspect="auto")
        axis.grid(False)
        axis.set_title("Loss + weights" if panel == panels[0] else "Size + loss + weights", loc="left", weight="bold")
        axis.set_xticks(np.arange(len(protocols)), [PROTOCOL_LABELS[p] for p in protocols], rotation=32, ha="right")
        axis.set_yticks(np.arange(len(features)), [FEATURE_LABELS[name] for name in features])
        for i, values in enumerate(matrix):
            for j, value in enumerate(values):
                text = "—" if not np.isfinite(value) else "0.00" if abs(value) < 0.005 else f"{value:+.2f}"
                axis.text(j, i, text, va="center", ha="center", fontsize=9,
                          color="white" if np.isfinite(value) and abs(value) > 0.62 * limit else "#222222")
    fig.colorbar(heat, ax=axes, shrink=0.76, label="Change in log₁₀ MAE after removal")
    save_figure(fig, folder, "leave_one_feature_out")


def shift_figure(folder, diagnostics):
    shift = {r["feature"]: r for r in diagnostics.distributions
             if r["protocol"] == "transfer_early" and r["signals"] == "loss+weights"}
    case = {r["feature"]: r for r in diagnostics.contributions if r["protocol"] == "pythia_size_holdout"
            and r["signals"] == "loss+weights" and r["trajectory"] == "pythia-31m" and r["ref"] == "step30000"}
    if not shift or not case:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.5), layout="constrained")
    axis = axes[0]
    for i, (name, row) in enumerate(shift.items()):
        axis.plot([row["calibration_min_z"], row["calibration_max_z"]], [i - 0.12] * 2, "o-", ms=3, lw=2,
                  color="#006b83", label="Pythia calibration" if i == 0 else None)
        axis.plot([row["test_min_z"], row["test_max_z"]], [i + 0.12] * 2, "s-", ms=3, lw=2,
                  color="#a84f14", label="DataDecide test" if i == 0 else None)
    axis.set_yticks(range(len(shift)), [FEATURE_LABELS[name] for name in shift])
    axis.axvline(0, color="#7b8791", lw=0.8, ls="--")
    axis.invert_yaxis()
    axis.set(xlabel="Training-fold z-score", title="A  Early Pythia → DataDecide")
    axis.legend(frameon=False, loc="lower right")

    axis = axes[1]
    rows = list(case.values())
    bars = [row["log10_contribution"] for row in rows]
    axis.barh(range(len(rows)), bars, color=["#a84f14" if v > 0 else "#006b83" for v in bars], height=0.63)
    axis.set_yticks(range(len(rows)), [FEATURE_LABELS[row["feature"]] for row in rows])
    axis.axvline(0, color="#7b8791", lw=0.8)
    axis.invert_yaxis()
    axis.set(xlabel="Contribution to predicted log₁₀ tokens",
             title=f"B  Pythia 31M at step 30,000 · {rows[0]['predicted_over_reference']:.1f}× overestimate")
    save_figure(fig, folder, "shift_and_outlier")


def coverage_figure(folder, rows):
    available = {r["protocol"] for r in rows}
    protocols = [p for p in ("pythia_size_holdout", "datadecide_size_holdout", "transfer_early",
                              "standard_seed_holdout", "standard_size_holdout", "paired_corpus_transfer") if p in available]
    if not protocols:
        return
    fig, grid = plt.subplots(1, len(protocols), figsize=(3.4 * len(protocols), 4.15), squeeze=False, layout="constrained")
    for axis, protocol in zip(grid[0], protocols, strict=True):
        cohort = [r for r in rows if r["protocol"] == protocol]
        base = next(r for r in cohort if r["policy"] == "none")
        factor = base["geometric_error_factor"]
        if factor is not None:
            axis.scatter(100, factor, color="#222222", marker="D", s=33, label="All predictions", zorder=5)
        for name, (label, color, marker) in POLICY_LABELS.items():
            points = sorted((r for r in cohort if r["policy"] == name and r["accepted"]
                             and r.get("geometric_error_factor") is not None), key=lambda r: r["coverage_percent"])
            axis.plot([r["coverage_percent"] for r in points], [r["geometric_error_factor"] for r in points],
                      marker=marker, ms=4, color=color, label=label)
        supported = [r for r in cohort if r["policy"] != "none"]
        if not supported or not any(r["accepted"] for r in supported):
            message = "No predictions retained\nat the tested thresholds" if supported else "One calibration trajectory\nper fold"
            axis.text(0.46, 0.45, message, transform=axis.transAxes, ha="center", va="center", color="#4b5560")
        factors = [r["geometric_error_factor"] for r in cohort if r.get("geometric_error_factor") is not None]
        linear = len(factors) > 1 and max(factors) / min(factors) < 2
        axis.set(xlim=(-2, 103), xlabel="Checkpoint coverage (%)", yscale="linear" if linear else "log",
                 title=PROTOCOL_LABELS[protocol])
        if linear:
            axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.3g}×"))
    grid[0, 0].set_ylabel("Geometric error factor on retained checkpoints")
    handles, labels = grid[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=min(4, len(handles)), frameon=False)
    save_figure(fig, folder, "coverage_error")


def write_publication_figures(folder, ablations, diagnostics, coverage):
    folder.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.axisbelow": True, "grid.alpha": 0.18, "pdf.fonttype": 42}):
        ablation_figure(folder, ablations)
        shift_figure(folder, diagnostics)
        coverage_figure(folder, coverage)
