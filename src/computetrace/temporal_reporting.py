"""Coverage, paired trajectory contrasts and extrapolation-distance plots."""
from collections import Counter, defaultdict

import numpy as np

from .grid_reporting import paired_row, paired_summary, error_columns
from .numerics import from_log10


def score(rows):
    counts = Counter(r["status"] for r in rows)
    valid = [r for r in rows if r["status"] == "ok"]
    errors = np.array([r["signed_log10_error"] for r in valid])
    hits = sum(r["within_30"] for r in valid)
    mae = np.mean(abs(errors)) if valid else None
    return {
        "n": len(rows), "trajectories": len({r["target"] for r in rows}),
        "predicted": len(valid), "coverage": len(valid) / len(rows) if rows else None,
        "unidentifiable": counts["unidentifiable"], "failed": counts["fit_failed"],
        "impossible": counts["impossible_inversion"], "nonfinite": counts["nonfinite"],
        "within_30_count": hits, "conditional_hit_rate": hits / len(valid) if valid else None,
        "underestimates": int(sum(errors < 0)), "conditional_bias": np.mean(errors) if valid else None,
        "conditional_log10_mae": mae, "conditional_factor": from_log10(mae) if valid else None,
    }


def summarize(predictions, by_size=False):
    groups = defaultdict(list)
    for row in predictions:
        key = tuple(row[k] for k in ("protocol", "schedule", "method", "signals"))
        for size in (("all", row["size"]) if by_size else ("all",)):
            groups[(*key, size)].append(row)
    return [{"protocol": protocol, "schedule": schedule, "method": method,
             "signals": signals, "size": size, **score(rows)}
            for (protocol, schedule, method, signals, size), rows in groups.items()]


def paired(predictions):
    """Reuse the study's stratified bootstrap, pairing only finite estimates."""
    panels = defaultdict(dict)
    for r in predictions:
        key = (r["protocol"], r["schedule"], r["method"], r["signals"])
        if r["checkpoint_id"] in panels[key]:
            raise ValueError(f"Duplicate prediction in {key}")
        panels[key][r["checkpoint_id"]] = r

    def as_grid(row):
        return row | {"family": "controlled", "trajectory": row["target"], "ref": row["checkpoint_id"],
                      "absolute_log10_residual": abs(row["signed_log10_error"]),
                      **error_columns(row["signed_log10_error"])}

    results = []
    for key, estimates in panels.items():
        protocol, schedule, method, panel = key
        contrasts = []
        if method == "ridge" and panel == "loss+weights":
            contrasts.extend((protocol, schedule, m, p) for m, p in (
                ("ridge", "loss"), ("ridge", "weights"), ("log_log", "loss"),
                ("power", "loss"), ("power_constrained", "loss")))
        if schedule != "restricted" and method == "ridge":
            contrasts.append((protocol, "restricted", method, panel))
        for base in contrasts:
            reference = panels[base]
            if reference.keys() != estimates.keys():
                raise ValueError("Unpaired test observations")
            names = {"comparison": "temporal", "protocol": protocol,
                     "baseline": "/".join(base[1:]), "candidate": "/".join(key[1:])}
            pairs = [paired_row(as_grid(reference[k]), as_grid(row)) | names | {"paired_prediction_rows": 1}
                     for k, row in estimates.items() if row["status"] == reference[k]["status"] == "ok"]
            if pairs:
                results.extend(r | {"eligible": len(estimates)} for r in paired_summary(pairs, 20000)
                               if r["metric"] in ("absolute_log10_error_reduction", "within_30_gain"))
            else:
                results.append(names | {"eligible": len(estimates), "checkpoints": 0, "trajectories": 0})
    return results


BINS = ("(1,1.25]", "(1.25,1.5]", "(1.5,2]", "(2,3]", ">3")


def ratio_bin(ratio):
    if ratio <= 1:
        raise ValueError("Forward extrapolation requires a ratio above one")
    return BINS[np.searchsorted([1.25, 1.5, 2., 3.], ratio)]


def ratio_scores(predictions):
    groups = defaultdict(list)
    for row in predictions:
        if row["protocol"].startswith("forward") and row["schedule"] == "restricted":
            key = row["protocol"], row["method"], row["signals"], ratio_bin(row["ratio"])
            groups[key].append(row)
    return [{"protocol": protocol, "method": method, "signals": signals, "bin": interval, **score(rows)}
            for (protocol, method, signals, interval), rows in groups.items()]


def plot_ratios(output, rows):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.7))
    colors = {"loss": "#007468", "weights": "#be4a16", "loss+weights": "#354bac"}
    for ax, percent in zip(axes, (20, 40)):
        panel = [r for r in rows if r["protocol"] == f"forward{percent}" and r["method"] == "ridge"]
        labels = [b for b in BINS if any(r["bin"] == b for r in panel)]
        for (signal, color), marker in zip(colors.items(), ("o", "s", "^")):
            points = {r["bin"]: r for r in panel if r["signals"] == signal}
            ax.plot(range(len(labels)), [points[b]["conditional_log10_mae"] for b in labels],
                    marker=marker, lw=2, ms=6, color=color, label=signal.replace("+", " + ").capitalize())
        ax.set_xticks(range(len(labels)), [f"{b}\nn={points[b]['n']}" for b in labels], fontsize=9)
        ax.set_title(f"Calibration through {percent}% of planned tokens", fontsize=11, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.25)
        ax.margins(x=.12, y=.10)
        ticks = [1, 10, 100, 1000, 10000, 100000, 1000000] if percent == 20 else [1, 1.25, 1.5, 2, 3, 5, 10, 15]
        ax.set_yticks(np.log10(ticks), [f"{n:,}×" for n in ticks])
        ax.set_ylim(bottom=-.12 if percent == 20 else -.03)
    axes[0].set_ylabel("Geometric error factor (log scale)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.supxlabel("Test tokens / largest observed calibration exposure", fontsize=11, y=.045)
    fig.subplots_adjust(bottom=.22, top=.79, left=.135, right=.98, wspace=.24)
    for ext in ("pdf", "png"):
        fig.savefig(output / f"extrapolation.{ext}", dpi=190, metadata={"CreationDate": None} if ext == "pdf" else {})
    plt.close(fig)
