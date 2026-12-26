"""Reanalyze the published standard Pythia predictions with paired cluster intervals."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path
from platform import python_version
from random import Random
from statistics import mean

from .study import write_csv, write_json
from .grid_reporting import error_columns


PROTOCOLS = ("standard_seed_holdout", "standard_size_holdout")
GRID_COMPARISONS = {"seed_holdout": "known_duration_vs_double_holdout",
                    "matched_step_control": "matched_control_vs_double_holdout"}
SCHEMES = ("trajectory_within_size", "trajectory_unstratified", "seed_across_sizes", "checkpoint_iid_diagnostic")
METRICS = ("log_mae_gain", "within_30_gain")
SOURCE = Path("results/v0.2/seeds/predictions.csv")
STANDARD_GRID = {f"step{s}": s * 2_097_152 for s in (1000, 3000, 10000, 30000, 100000, 143000)}


@dataclass(frozen=True)
class CheckpointDelta:
    protocol: str
    size: str
    seed: int
    trajectory: str
    log_mae_gain: float
    within_30_gain: float
    checkpoint: str = ""


def validate_panel(rows, protocols) -> None:
    expected = Counter((f"{size}-seed{seed}", ref) for size in ("pythia-14m", "pythia-31m", "pythia-70m")
                       for seed in (1, 2, 3) for ref in STANDARD_GRID)
    for protocol in protocols:
        counts = Counter((row.trajectory, row.checkpoint) for row in rows if row.protocol == protocol)
        if counts != expected:
            raise ValueError(f"expected 54 paired checkpoints in nine complete trajectories for {protocol}")


def score_prediction(row):
    if row["family"] != "pythia-standard" or STANDARD_GRID.get(row["ref"]) != int(row["tokens"]):
        raise ValueError("Invalid family, checkpoint or token count for the standard panel")
    residual = float(row["log10_residual"])
    if (not isfinite(residual) or float(row["absolute_log10_residual"]) != abs(residual)
            or not 0 <= float(row["absolute_relative_token_error"]) < float("inf")):
        raise ValueError("Invalid standard panel error")
    return abs(residual), int(error_columns(residual)["within_30"])


def load_deltas(path: Path) -> tuple[CheckpointDelta, ...]:
    pairs = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (row["protocol"] not in PROTOCOLS or row["method"] != "ridge"
                    or row["signals"] not in ("loss", "loss+weights")):
                continue
            key = row["protocol"], row["trajectory"], row["ref"]
            if row["signals"] in pairs[key]:
                raise ValueError(f"duplicate checkpoint prediction in {key}")
            pairs[key][row["signals"]] = row
    candidates = []
    for (protocol, trajectory, ref), pair in sorted(pairs.items()):
        if set(pair) != {"loss", "loss+weights"}:
            raise ValueError(f"incomplete prediction pair in {protocol}/{trajectory}/{ref}")
        loss, augmented = pair["loss"], pair["loss+weights"]
        if loss["tokens"] != augmented["tokens"]:
            raise ValueError(f"reference tokens differ in {protocol}/{trajectory}/{ref}")
        loss_error, loss_ok = score_prediction(loss)
        joint_error, joint_ok = score_prediction(augmented)
        size, seed = trajectory.rsplit("-seed", 1)
        candidates.append(CheckpointDelta(protocol, size, int(seed), trajectory, loss_error - joint_error,
                                          joint_ok - loss_ok, ref))
    validate_panel(candidates, PROTOCOLS)
    return tuple(candidates)


def load_grid_deltas(path: Path) -> tuple[CheckpointDelta, ...]:
    """Average the alternative-duration controls within a checkpoint before clustering."""
    protocol_counts = {"seed_holdout": 1, "seed_step_holdout": 1, "matched_step_control": 5}
    pairs = defaultdict(lambda: defaultdict(dict))
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (row["comparison"] != "standard_pythia_same_size" or row["method"] != "ridge"
                    or row["signals"] != "loss+weights" or row["protocol"] not in protocol_counts):
                continue
            key = row["trajectory"], row["ref"]
            folds = pairs[key][row["protocol"]]
            if row["fold"] in folds:
                raise ValueError(f"duplicate grid prediction in {key}")
            folds[row["fold"]] = row
    result = []
    for (trajectory, ref), protocols in sorted(pairs.items()):
        if {protocol: len(folds) for protocol, folds in protocols.items()} != protocol_counts:
            raise ValueError(f"incomplete grid prediction pairing in {trajectory}/{ref}")
        double, = protocols["seed_step_holdout"].values()
        target_error, target_success = score_prediction(double)
        if int(double["calibration_n"]) != 10 or int(next(iter(protocols["seed_holdout"].values()))["calibration_n"]) != 12:
            raise ValueError(f"Unexpected calibration size in {trajectory}/{ref}")
        removed = {int(row["control_removed_tokens"]) for row in protocols["matched_step_control"].values()}
        if removed != set(STANDARD_GRID.values()) - {int(double["tokens"])}:
            raise ValueError(f"Expected each alternative duration exactly once in {trajectory}/{ref}")
        size, seed = trajectory.rsplit("-seed", 1)
        for baseline, contrast in GRID_COMPARISONS.items():
            members = list(protocols[baseline].values())
            if any(row["tokens"] != double["tokens"] for row in members):
                raise ValueError(f"reference tokens differ in {trajectory}/{ref}")
            if baseline == "matched_step_control" and any(row["calibration_n"] != double["calibration_n"] for row in members):
                raise ValueError(f"calibration size differs in {trajectory}/{ref}")

            errors, successes = zip(*(score_prediction(row) for row in members), strict=True)
            result.append(CheckpointDelta(contrast, size, int(seed), trajectory, target_error - mean(errors),
                                          mean(successes) - target_success, ref))
    validate_panel(result, GRID_COMPARISONS.values())
    return tuple(result)


def interval(rows: tuple[CheckpointDelta, ...], metric: str, scheme: str, replicates: int) -> dict:
    if scheme not in SCHEMES or metric not in METRICS or not rows or replicates < 1:
        raise ValueError("invalid bootstrap input")
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        if scheme == "trajectory_within_size":
            key = row.size, row.trajectory
        elif scheme == "trajectory_unstratified":
            key = "all", row.trajectory
        elif scheme == "seed_across_sizes":
            key = "all", row.seed
        else:
            key = "all", index
        groups[key].append(getattr(row, metric))
    strata = defaultdict(list)
    for (stratum, _), values in groups.items():
        strata[stratum].append((sum(values), len(values)))
    rng = Random(1977)
    draws = []
    for _ in range(replicates):
        sampled = [block for blocks in strata.values() for block in rng.choices(blocks, k=len(blocks))]
        draws.append(sum(total for total, _ in sampled) / sum(count for _, count in sampled))
    draws.sort()
    last = len(draws) - 1
    return {"checkpoints": len(rows), "blocks": len(groups), "estimate": mean(getattr(row, metric) for row in rows),
            "ci_low": draws[round(last * .025)], "ci_high": draws[round(last * .975)]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=SOURCE)
    parser.add_argument("--grid-predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=20_000)
    args = parser.parse_args()
    if args.output.exists() or args.bootstrap < 1:
        parser.error("use a new output directory and a positive bootstrap count")
    data = load_deltas(args.predictions)
    protocols = PROTOCOLS
    if args.grid_predictions:
        data += load_grid_deltas(args.grid_predictions)
        protocols += tuple(GRID_COMPARISONS.values())
    intervals, trajectories, influence = [], [], []
    for protocol in protocols:
        rows = tuple(row for row in data if row.protocol == protocol)
        groups = defaultdict(list)
        for row in rows:
            groups[row.trajectory].append(row)
        for group in groups.values():
            first = group[0]
            trajectories.append({"protocol": protocol, "trajectory": first.trajectory, "size": first.size,
                                 "seed": first.seed, "checkpoints": len(group)}
                                | {metric: mean(getattr(row, metric) for row in group) for metric in METRICS})
        for metric in METRICS:
            for scheme in SCHEMES:
                intervals.append({"protocol": protocol, "metric": metric, "scheme": scheme}
                                 | interval(rows, metric, scheme, args.bootstrap))
            for unit in ("trajectory", "seed", "size"):
                for held_out in sorted({getattr(row, unit) for row in rows}):
                    keep = [getattr(row, metric) for row in rows if getattr(row, unit) != held_out]
                    influence.append({"protocol": protocol, "metric": metric, "omitted_unit": unit,
                                      "omitted_group": held_out, "checkpoints": len(keep), "estimate": mean(keep)})

    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "intervals.csv", intervals)
    write_csv(args.output / "trajectory_effects.csv", trajectories)
    write_csv(args.output / "leave_one_out.csv", influence)
    write_csv(args.output / "paired_checkpoints.csv", [asdict(row) for row in data])
    with args.predictions.open("rb") as handle:
        sha = file_digest(handle, "sha256").hexdigest()
    metadata = {"classification": "retrospective_fixed_predictions", "predictions": args.predictions.as_posix(),
                "predictions_sha256": sha, "bootstrap_replicates": args.bootstrap, "python": python_version(),
                "checkpoints_per_protocol": 54, "trajectories_per_protocol": 9, "sizes": 3, "architecture_families": 1}
    if args.grid_predictions:
        with args.grid_predictions.open("rb") as handle:
            metadata.update(grid_predictions=args.grid_predictions.as_posix(), grid_predictions_sha256=file_digest(handle, "sha256").hexdigest())
    write_json(args.output / "metadata.json", metadata)
    print(json.dumps({"intervals": len(intervals), "trajectory_effects": len(trajectories)}))


if __name__ == "__main__":
    main()
