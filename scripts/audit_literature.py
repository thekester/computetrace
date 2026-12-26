"""Verify the comparison tables and plot the exploratory relabeling and transfer results."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np

from computetrace.controlled_data import sha256_file
from computetrace.study import load_manifest, read_csv, write_csv, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    start = time.perf_counter()
    out = root / "checks"
    out.mkdir(parents=True, exist_ok=False)
    hashes = {}

    def table(path):
        hashes[path.as_posix()] = sha256_file(path)
        return read_csv(path)

    clocks = []
    for file in ("checkpoints", "pythia-standard-seeds", "pythia-standard-corpus", "pythia-31m-transition"):
        path = Path("configs") / f"{file}.csv"
        hashes[path.as_posix()] = sha256_file(path)
        rows = [r for r in load_manifest(path) if r.family.startswith("pythia")]
        clocks.append({"file": str(path.as_posix()), "pythia_rows": len(rows)})
    reference = table(Path("results/compute_references.csv"))
    updated = table(root / "compute/compute_references.csv")
    if len(reference) != len(updated) or any(row[k] != new[k] for row, new in zip(reference, updated) for k in row):
        raise ValueError("A historical compute field changed")
    scores = {}
    for folder, filename, protocols in (
            ("grid", "summary", ["seed_holdout", "seed_step_holdout", "size_holdout"]),
            ("pilot", "feature_comparison", ["pythia_size_holdout", "datadecide_size_holdout",
                                               "transfer_early", "transfer_full"])):
        for row in table(root / folder / f"{filename}.csv"):
            if row["protocol"] in protocols and row.get("scope", row.get("support_region")) == "all":
                scores[row["protocol"], row["signals"]] = float(row["geometric_error_factor"])
    for row in table(root / "symmetry/summary.csv"):
        key = row["signals"].replace("weights", "exact_weights") if row["statistics"] == "exact" else row["signals"]
        scores["irregular", key] = float(row["geometric_error_factor"])
    values = defaultdict(list)
    for row in table(root / "symmetry/predictions.csv"):
        values[row["statistics"], row["signals"], row["trajectory"]].append(float(row["prediction_change_factor"]))
    per_run = [{"statistics": kind, "signals": panel, "trajectory": name, "checkpoints": len(v),
                "median_change_factor": np.median(v), "max_change_factor": max(v),
                "changes_above_1_1x": sum(x > 1.1 for x in v)} for (kind, panel, name), v in sorted(values.items())]
    write_csv(out / "by_trajectory.csv", per_run)
    protocols = {"irregular": "TinyStories · irregular",
                 "seed_holdout": "Standard Pythia · seed", "seed_step_holdout": "Standard · seed and step",
                 "size_holdout": "Standard · size", "pythia_size_holdout": "Deduplicated · size",
                 "datadecide_size_holdout": "DataDecide · size",
                 "transfer_early": "Cross-family · early", "transfer_full": "Cross-family · primary"}
    effects = []
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained", width_ratios=(1, 1.3))
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dde3e9", linewidth=.7)
    for panel, label, color, marker, offset in (("weights", "Weights", "#007570", "o", -.13),
                                                ("loss+weights", "Loss + weights", "#aa4128", "s", .13)):
        for i, protocol in enumerate(protocols):
            a = scores[protocol, panel]
            b = scores[protocol, panel.replace("weights", "exact_weights")]
            effects.append({"protocol": protocol, "signals": panel, "sampled_factor": a,
                            "exact_factor": b, "delta_log10_mae": np.log10(b / a)})
            right.scatter(np.log10(b / a), i + offset, color=color, marker=marker, s=35)
        changes = sorted(v for (kind, signal, _), group in values.items()
                         if signal == panel and kind == "sampled" for v in group)
        left.step([1, *changes], np.arange(len(changes) + 1) / len(changes), where="post",
                  color=color, linewidth=2, label=label)
    left.axvline(1.1, color="#5b6673", linestyle=":", linewidth=1)
    left.set(xlim=(1, 2.2), ylim=(0, 1.03), xlabel="Factor between estimates before and after relabeling",
             ylabel="Cumulative fraction of checkpoints")
    left.legend(frameon=False, loc="lower right")
    left.set_title("A   Sampled features on TinyStories", loc="left", weight="bold", fontsize=12, pad=12)
    right.axvline(0, color="#5b6673", linewidth=1)
    right.set_yticks(range(len(protocols)), labels=list(protocols.values()))
    right.invert_yaxis()
    right.set_xlabel("Change in MAE (log₁₀ tokens)   ·   negative favors exact")
    right.set_title("B   Exact minus sampled", loc="left", weight="bold", fontsize=12, pad=12)
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"symmetry-transfer.{suffix}", dpi=250, bbox_inches="tight")
    plt.close(fig)
    write_csv(out / "error_changes.csv", effects)
    write_json(out / "verification.json", {"status": "EXPLORATORY", "manifest_checks": clocks,
               "unchanged_compute_rows": len(reference), "inputs_sha256": hashes,
               "elapsed_seconds": round(time.perf_counter() - start, 3)})


if __name__ == "__main__":
    main()
