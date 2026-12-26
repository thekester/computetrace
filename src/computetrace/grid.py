"""Checkpoint-grid experiments on measured features and separate exposure labels."""

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

from threadpoolctl import threadpool_limits

from .analysis import EXACT_WEIGHTS, GRID_PROTOCOLS, LOSS, SIGNALS, WEIGHTS, make_grid_folds, metrics, predictions_for, trajectory_macro_metrics
from .grid_reporting import checkpoint_key, error_columns, score_group, write_grid_tables, write_schedule_comparison
from .numerics import finite_mean, from_log10
from .paired_grid import BOOTSTRAP_REPLICATES, PROTOCOLS as PAIRED_PROTOCOLS, paired_schedule_folds
from .study import read_csv, validate_exposure, write_csv, write_json

PUBLIC_INPUTS = (
    Path("results/features.csv"), Path("results/pythia-standard-seeds/features.csv"),
    Path("results/pythia-standard-corpus/features.csv"),
)
GRID_VARIANTS = (("median", "none"), ("ridge", "loss"), ("ridge", "weights"), ("ridge", "loss+weights"))
CONTROLLED_FEATURES = ("validation_nll", *WEIGHTS)
DISJOINT_DURATIONS = {"seed_step_holdout", "interpolation_holdout", "extrapolation_holdout",
                      "irregular_grid_holdout", "paired_irregular_grid"}
TEMPORAL = DISJOINT_DURATIONS | {"seed_holdout", "matched_step_control"}
CANDIDATE_PANELS = {
    "fan_in_rms": LOSS + ("weight_rms_times_sqrt_fan_in",) + WEIGHTS[1:],
    "matrix_type_rms": LOSS + ("weight_rms_attention_qkv", "weight_rms_attention_output", "weight_rms_mlp_expansion",
                               "weight_rms_mlp_contraction") + WEIGHTS[1:],
    "layer_quantiles": LOSS + WEIGHTS + ("weight_layer_q05", "weight_layer_q50", "weight_layer_q95"),
    "exact_kurtosis": LOSS + tuple("weight_exact_kurtosis" if name == "weight_kurtosis" else name for name in WEIGHTS),
    "stable_rank": LOSS + WEIGHTS + ("weight_approx_stable_rank",),
}


def controlled_rows(features_path, truth_path, *, require_primary=False):
    features, truth = read_csv(features_path), read_csv(truth_path)
    if not features or not truth:
        raise ValueError("Controlled features and ground truth must contain checkpoints")
    lookup = {row["checkpoint_id"]: row for row in features}
    ids = {row["checkpoint_id"] for row in truth}
    if len(lookup) != len(features) or len(ids) != len(truth) or set(lookup) != ids:
        raise ValueError("Controlled features and ground truth must join one-to-one")
    forbidden = set(truth[0]) - {"checkpoint_id"}
    if forbidden & set(features[0]):
        raise ValueError("Ground-truth metadata appears in the controlled features input")
    if require_primary and any(row["role"] != "primary" for row in truth):
        raise ValueError("Unexpected non-primary row in the reserved cohort")
    return [row | {name: lookup[row["checkpoint_id"]][name] for name in CONTROLLED_FEATURES}
            for row in truth if row["role"] == "primary"]


def join_candidate_profiles(rows, profiles):
    groups = {checkpoint_key(row): row for row in profiles}
    if len(groups) != len(profiles) or {checkpoint_key(row) for row in rows} != groups.keys():
        raise ValueError("Candidate profiles must join one-to-one with the selected feature panel")
    for column in ("weight_approx_stable_rank", *EXACT_WEIGHTS[3:]):
        if len({profile.get(column, "") != "" for profile in profiles}) > 1:
            raise ValueError(f"Incomplete candidate profile column: {column}")
    if profiles and sum(profiles[0].get(k, "") != "" for k in ("weight_exact_skew", "weight_exact_near_zero")) == 1:
        raise ValueError("Incomplete all-entry profile")
    panels = {name: columns for name, columns in CANDIDATE_PANELS.items()
              if name != "stable_rank" or all(row.get("weight_approx_stable_rank", "") != "" for row in profiles)}
    if all(all(profile.get(key, "") != "" for key in EXACT_WEIGHTS[3:]) for profile in profiles):
        panels.update({"exact_weights": EXACT_WEIGHTS, "loss+exact_weights": LOSS + EXACT_WEIGHTS})
    columns = set().union(*panels.values()) - set(LOSS + WEIGHTS)
    joined = []
    for row in rows:
        profile = groups[checkpoint_key(row)]
        if int(row["step"]) != int(profile["step"]) or row["revision"] != profile["revision"]:
            raise ValueError(f"Candidate profile revision or step differs for {checkpoint_key(row)}")
        if any(not math.isclose(float(row[name]), float(profile[name]), abs_tol=1e-12, rel_tol=0)
               for name in WEIGHTS):
            raise ValueError(f"Candidate profile baseline differs for {checkpoint_key(row)}")
        joined.append(row | {name: profile[name] for name in columns})
    return joined, panels


def balanced_metrics(rows):
    """Weight alternatives equally within a checkpoint, then checkpoints within a run."""
    score = metrics(rows)
    macro = trajectory_macro_metrics(rows)
    checkpoints = defaultdict(list)
    for row in rows:
        checkpoints[checkpoint_key(row)].append(row)
    if len({len(group) for group in checkpoints.values()}) > 1:
        by_run = defaultdict(list)
        for (family, trajectory, _), group in checkpoints.items():
            by_run[family, trajectory].append(metrics(group))
        for key in ("log10_mae", "within_30_percent", "mape_percent", "compute_mape_percent"):
            score[key] = finite_mean([r[key] for run in by_run.values() for r in run])
            if "macro_" + key in macro:
                macro["macro_" + key] = finite_mean([finite_mean([r[key] for r in run]) for run in by_run.values()])
        macro["macro_geometric_error_factor"] = from_log10(macro["macro_log10_mae"])
        # These legacy row-level summaries have no specified unequal-control weighting.
        score.update(spearman=None, log10_r2=None, median_predicted_over_reference=None)
    return score | macro


def summary_rows(predictions):
    groups = defaultdict(list)
    for row in predictions:
        fields = row["protocol"], row["comparison"], row["method"], row["signals"]
        groups[(*fields, "all")].append(row)
        if row["duration_region"]:
            groups[(*fields, row["duration_region"])].append(row)
    for (protocol, comparison, method, signals, region), group in groups.items():
        score = balanced_metrics(group)
        factors = score_group(group)
        yield {"protocol": protocol, "comparison": comparison, "method": method, "signals": signals,
               "support_region": region, "prediction_rows": len(group),
               "unique_checkpoints": len({checkpoint_key(row) for row in group}),
               "calibration_checkpoints_min": min(row["calibration_n"] for row in group),
               "calibration_checkpoints_max": max(row["calibration_n"] for row in group),
               "within_30_count": sum(row["within_30"] for row in group),
               **score,
               "within_30_percent": 100 * factors["within_30_fraction"],
               **{name: factors[name] for name in ("checkpoints", "log10_mae", "geometric_error_factor",
                                                    "median_error_factor", "above_2x_fraction", "above_10x_fraction")}}


def write_grid_analysis(rows, output: Path, protocols, *, candidates=None, paired_plan=None, replicates=BOOTSTRAP_REPLICATES):
    validate_exposure(rows)
    if len({checkpoint_key(row) for row in rows}) != len(rows):
        raise ValueError("Input checkpoint identities must be unique")
    is_paired = paired_plan is not None
    if is_paired and not set(PAIRED_PROTOCOLS) <= set(protocols):
        raise ValueError("The paired-grid evaluation requires both schedules")
    if is_paired and (replicates != BOOTSTRAP_REPLICATES or candidates is not None):
        raise ValueError("The frozen evaluation fixes the feature panels and bootstrap count")
    all_folds = list(paired_schedule_folds(rows, paired_plan) if is_paired else make_grid_folds(rows))
    folds = [case for case in all_folds if case.fold.protocol in protocols]
    if not folds:
        raise ValueError("The inputs contain no usable checkpoint-grid folds")
    regions = {}
    # Compute region membership from the double exclusion, including when a baseline is selected by itself.
    for case in all_folds:
        fold = case.fold
        if fold.protocol in {"interpolation_holdout", "extrapolation_holdout"}:
            regions[(case.comparison, checkpoint_key(fold.test[0]))] = fold.protocol.removesuffix("_holdout")
    predictions, membership = [], []
    controlled_panels = SIGNALS | {"loss": ("validation_nll",), "loss+weights": CONTROLLED_FEATURES}
    public_panels = SIGNALS | (candidates or {})
    variants = GRID_VARIANTS + tuple(("ridge", name) for name in candidates or {})
    for case in folds:
        fold = case.fold
        train_steps, test_steps = ({int(row["step"]) for row in members} for members in (fold.train, fold.test))
        train_counts, test_counts = ({int(row["train_tokens"]) for row in members} for members in (fold.train, fold.test))
        if fold.protocol in DISJOINT_DURATIONS:
            if train_counts & test_counts or (case.require_disjoint_steps and train_steps & test_steps):
                raise ValueError(f"Exposure leaks across {fold.protocol}/{fold.name}")
        if fold.protocol in {"matched_step_control", "paired_shared_grid"} and not test_counts <= train_counts:
            raise ValueError(f"Shared-duration calibration lost a test exposure in {fold.name}")
        if fold.protocol == "matched_step_control" and case.control_removed_tokens in train_counts:
            raise ValueError(f"Matched control retained the designated removed exposure in {fold.name}")
        identity = {"protocol": fold.protocol, "comparison": case.comparison, "fold": fold.name,
                    "calibration_n": len(fold.train), "control_removed_tokens": case.control_removed_tokens,
                    "require_disjoint_steps": case.require_disjoint_steps}
        for split, members in (("calibration", fold.train), ("test", fold.test)):
            membership.extend(identity | {"split": split, "family": row["family"], "trajectory": row["trajectory"],
                                          "ref": row["ref"], "step": row["step"], "tokens": row["train_tokens"],
                                          "size": row.get("size") or int(row["parameters"])}
                              for row in members)
        panels = controlled_panels if fold.test[0]["family"] == "controlled" else public_panels
        test = {checkpoint_key(row): row for row in fold.test}
        for row in predictions_for(fold, variants=variants, feature_panels=panels):
            key = checkpoint_key(row)
            target = test[key]
            region = regions.get((case.comparison, key)) if fold.protocol in TEMPORAL else None
            predictions.append(row | identity | error_columns(row["log10_residual"]) | {
                "duration_region": region, "step": int(target["step"]), "size": target.get("size") or int(target["parameters"]),
                "parameters": int(target["parameters"]), "analysis_status": "exploratory" if row["signals"] in (candidates or {})
                else ("frozen_protocol" if is_paired else "cached_evaluation")})
    summaries = list(summary_rows(predictions))
    write_csv(output / "predictions.csv", predictions)
    write_csv(output / "summary.csv", summaries)
    write_csv(output / "split_membership.csv", membership)
    write_grid_tables(output, predictions, replicates)
    if is_paired:
        write_schedule_comparison(output, predictions)
    return {"folds": len(folds), "protocols_executed": sorted({case.fold.protocol for case in folds}),
            "prediction_rows": len(predictions)}


def plot_grid(output: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator

    panels = (
        ("standard_pythia_same_size", "Standard Pythia", (
            ("seed_holdout", "Seed held out"), ("matched_step_control", "Other duration removed"),
            ("seed_step_holdout", "Test duration removed"))),
        ("controlled_same_size", "TinyStories controlled history", (
            ("seed_step_holdout", "All held-out durations"), ("interpolation_holdout", "Interpolation"),
            ("extrapolation_holdout", "Extrapolation"))),
    )
    scores = {(row["comparison"], row["protocol"], row["signals"]): row for row in read_csv(output / "summary.csv")
              if row["method"] == "ridge" and row["support_region"] == "all"}
    signals = (("loss", "Loss"), ("weights", "Weights"), ("loss+weights", "Loss + weights"))
    for comparison, title, labels in panels:
        if not all((comparison, protocol, signal) in scores for protocol, _ in labels for signal, _ in signals):
            continue
        fig, (accuracy, error) = plt.subplots(1, 2, figsize=(10.5, 4), width_ratios=(1.2, 1), layout="constrained")
        for offset, (protocol, label) in enumerate(labels):
            rows = [scores[comparison, protocol, signal] for signal, _ in signals]
            x = [i + (offset - 1) * 0.24 for i in range(len(signals))]
            color = ("#3176A5", "#509481", "#B65337")[offset]
            bars = accuracy.bar(x, [float(row["within_30_percent"]) for row in rows], width=0.22, color=color, label=label)
            accuracy.bar_label(bars, [f"{row['within_30_count']}/{row['prediction_rows']}" for row in rows],
                               padding=(3, 10, 3)[offset], fontsize=7)
            error.plot(x, [float(row["geometric_error_factor"]) for row in rows], linestyle="none", marker="o", color=color)
        accuracy.set_ylim(0, 110)
        accuracy.set_yticks(range(0, 101, 20))
        accuracy.set_ylabel("Predictions within ±30% (%)")
        error.set_yscale("log")
        error.set_ylim(bottom=1)
        error.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 1.5, 2, 3, 4, 6, 8)))
        error.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        error.minorticks_off()
        error.set_ylabel("Geometric error factor (×)")
        for axis in (accuracy, error):
            axis.set_xticks(range(len(signals)), [label for _, label in signals])
            axis.grid(axis="y", alpha=0.25)
            axis.set_axisbelow(True)
            axis.spines[["right", "top"]].set_visible(False)
        fig.suptitle(title, x=0.02, ha="left", weight="bold")
        fig.legend(*accuracy.get_legend_handles_labels(), loc="outside lower center", ncols=len(labels), frameon=False)
        for suffix in ("png", "pdf"):
            fig.savefig(output / f"checkpoint_grid.{suffix}", dpi=300, bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, action="append")
    parser.add_argument("--controlled-features", type=Path)
    parser.add_argument("--controlled-truth", type=Path)
    parser.add_argument("--candidate-profiles", type=Path)
    parser.add_argument("--paired-grid-plan", type=Path)
    parser.add_argument("--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument("--protocol", choices=GRID_PROTOCOLS, action="append")
    parser.add_argument("--output", type=Path, default=Path("results/checkpoint-grid-evaluation"))
    args = parser.parse_args()
    published = Path("results").resolve()
    if args.output.resolve() == published or args.output.resolve().is_relative_to(published / "v0.2") or (
            args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir()))):
        parser.error("Choose an empty output directory outside the published results")
    if args.bootstrap_replicates < 1:
        parser.error("Bootstrap replicates must be positive")
    start = time.perf_counter()
    if args.controlled_features or args.controlled_truth:
        if not (args.controlled_features and args.controlled_truth) or args.features or args.candidate_profiles:
            parser.error("Supply both controlled tables, or public feature CSVs")
        inputs = (args.controlled_features, args.controlled_truth)
        rows = controlled_rows(*inputs, require_primary=bool(args.paired_grid_plan))
    else:
        inputs = args.features or PUBLIC_INPUTS
        rows = [row for path in inputs for row in read_csv(path)]
    candidates = None
    paired_plan = None
    if args.candidate_profiles:
        rows, candidates = join_candidate_profiles(rows, read_csv(args.candidate_profiles))
        inputs = (*inputs, args.candidate_profiles)
    if args.paired_grid_plan:
        if not args.controlled_features or args.protocol or args.bootstrap_replicates != BOOTSTRAP_REPLICATES:
            parser.error("The frozen paired plan requires the controlled tables and the prespecified evaluation settings")
        paired_plan = json.loads(args.paired_grid_plan.read_text(encoding="utf-8"))
        if not isinstance(paired_plan, dict):
            parser.error("The frozen paired plan must be a JSON object")
        inputs = (*inputs, args.paired_grid_plan)
    with threadpool_limits(limits=1):
        counts = write_grid_analysis(rows, args.output, args.protocol or GRID_PROTOCOLS, candidates=candidates,
                                     paired_plan=paired_plan, replicates=args.bootstrap_replicates)
    plot_grid(args.output)
    write_json(args.output / "run.json", counts | {
        "input_sha256": {path.as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
        "elapsed_seconds": round(time.perf_counter() - start, 3), "features": [name for _, name in GRID_VARIANTS],
        "exploratory_features": list(candidates or {}), "paired_bootstrap_replicates": args.bootstrap_replicates,
        "elapsed_unit": "wall seconds", "numeric_threads": 1,
    })


if __name__ == "__main__":
    main()
