"""Checkpoint-weighted error tables and paired trajectory resampling for grid evaluations."""

from collections import Counter, defaultdict
from itertools import combinations
import math
from pathlib import Path

import numpy as np

from .numerics import from_log10
from .paired_grid import BOOTSTRAP_REPLICATES, PRACTICAL_MARGIN, PROTOCOLS, make_plan
from .study import write_csv, write_json

FEATURES = ("loss", "weights", "loss+weights")
ERROR_FIELDS = ("absolute_log10_residual", "within_30", "above_2x", "above_10x")
GAIN_FIELDS = ("absolute_log10_error_reduction", "within_30_gain", "above_2x_reduction", "above_10x_reduction")


def checkpoint_key(row):
    return row["family"], row["trajectory"], row["ref"]


def error_columns(log_residual: float) -> dict:
    absolute = abs(log_residual)
    tolerance = 1e-14
    return {"multiplicative_error_factor": from_log10(absolute),
            "within_30": math.log10(.7) - tolerance <= log_residual <= math.log10(1.3) + tolerance,
            "above_2x": absolute > math.log10(2) + tolerance,
            "above_10x": absolute > 1 + tolerance}


def score_group(rows):
    frequency = Counter(map(checkpoint_key, rows))
    # Each checkpoint has a total weight of one, including repeated matched controls.
    weights = np.array([1 / frequency[checkpoint_key(row)] for row in rows])
    weights /= weights.sum()
    values = np.array([[row[column] for column in ERROR_FIELDS] for row in rows])
    weighted = weights @ values
    abs_log = weighted[0]
    coverage, over_two, over_ten = np.clip(weighted[1:], 0., 1.)
    order = np.argsort(values[:, 0], kind="stable")
    cumulative = np.cumsum(weights[order])
    center = int(np.searchsorted(cumulative + 1e-14, .5))
    median = from_log10(values[order[center], 0])
    if center + 1 < len(order) and math.isclose(cumulative[center], .5, rel_tol=0, abs_tol=1e-14):
        high = from_log10(values[order[center + 1], 0])
        median = median / 2 + high / 2 if median is not None and high is not None else None
    return {"prediction_rows": len(rows), "checkpoints": len(frequency),
            "trajectories": len({(row["family"], row["trajectory"]) for row in rows}),
            "log10_mae": abs_log, "geometric_error_factor": from_log10(abs_log),
            "median_error_factor": median, "within_30_fraction": coverage,
            "above_2x_fraction": over_two, "above_10x_fraction": over_ten}


def error_breakdowns(predictions):
    groups = defaultdict(list)
    for row in predictions:
        identity = row["comparison"], row["protocol"], row["method"], row["signals"]
        for axis in ("all", "step", "size", "trajectory"):
            level = ("all",) if axis == "all" else (row["family"], row[axis])
            groups[identity, axis, level].append(row)
    for ((comparison, protocol, method, signals), axis, level), group in groups.items():
        yield {"comparison": comparison, "protocol": protocol, "method": method, "signals": signals,
               "group_by": axis, "family": level[0] if axis != "all" else "", "group": level[-1], **score_group(group)}


def feature_pairs(predictions):
    folds = defaultdict(dict)
    for row in predictions:
        if row["method"] != "ridge":
            continue
        key = row["comparison"], row["protocol"], checkpoint_key(row), row["fold"]
        if row["signals"] in folds[key]:
            raise ValueError(f"Duplicate Ridge feature prediction for {key}")
        folds[key][row["signals"]] = row
    expected = frozenset().union(*folds.values())
    for (comparison, protocol, _, fold), rows in folds.items():
        if rows.keys() != expected:
            raise ValueError(f"Incomplete paired Ridge feature predictions in {protocol}/{fold}")
        pairs = list(combinations(FEATURES, 2)) + [
            ("weights" if name == "exact_weights" else "loss+weights", name)
            for name in sorted(expected - set(FEATURES))]
        for baseline, candidate in pairs:
            yield paired_row(rows[baseline], rows[candidate]) | {
                "comparison": comparison, "protocol": protocol, "baseline": baseline, "candidate": candidate,
                "fold": fold}


def paired_row(baseline, candidate):
    identity = ("family", "trajectory", "ref", "step", "size", "tokens")
    if any(baseline[name] != candidate[name] for name in identity):
        raise ValueError("Paired estimates must describe the same checkpoint")
    gain = [float(baseline[column]) - float(candidate[column]) for column in ERROR_FIELDS]
    gain[1] *= -1
    return {name: baseline[name] for name in identity} | dict(zip(GAIN_FIELDS, gain, strict=True))


def checkpoint_pairs(pairs):
    groups = defaultdict(list)
    for row in pairs:
        groups[(row["comparison"], row["protocol"], row["baseline"], row["candidate"], checkpoint_key(row))].append(row)
    for group in groups.values():
        values = np.array([[row[column] for column in GAIN_FIELDS] for row in group])
        means = dict(zip(GAIN_FIELDS, values.mean(axis=0), strict=True))
        return_fields = {key: value for key, value in group[0].items() if key != "fold"}
        yield return_fields | means | {"paired_prediction_rows": len(group)}


def paired_summary(pairs, replicates):
    groups = defaultdict(lambda: defaultdict(list))
    for row in pairs:
        groups[(row["comparison"], row["protocol"], row["baseline"], row["candidate"])][
            row["family"], row["size"], row["trajectory"]].append(row)
    for (comparison, protocol, baseline, candidate), blocks in groups.items():
        strata = defaultdict(list)
        for (family, size, _), group in blocks.items():
            strata[family, size].append(np.mean([[row[column] for column in GAIN_FIELDS] for row in group], axis=0))
        estimates = np.mean([effect for stratum in strata.values() for effect in stratum], axis=0)
        varying = sum(len(effects) > 1 for effects in strata.values())
        bounds = None
        if varying:
            rng = np.random.default_rng(433)
            draws = np.zeros((replicates, len(GAIN_FIELDS)))
            for stratum in strata.values():
                effects = np.array(stratum)
                indices = rng.integers(len(effects), size=(replicates, len(effects)))
                draws += effects[indices].sum(axis=1)
            bounds = np.quantile(draws / len(blocks), [.025, .975], axis=0)
        for index, name in enumerate(GAIN_FIELDS):
            yield {"comparison": comparison, "protocol": protocol, "baseline": baseline, "candidate": candidate,
                   "metric": name, "estimate": float(estimates[index]),
                   "ci_low": None if bounds is None else float(bounds[0, index]),
                   "ci_high": None if bounds is None else float(bounds[1, index]),
                   "trajectories": len(blocks), "checkpoints": sum(map(len, blocks.values())),
                   "paired_prediction_rows": sum(row["paired_prediction_rows"] for group in blocks.values() for row in group),
                   "strata": len(strata), "resampled_strata": varying,
                   "bootstrap_replicates": replicates if varying else 0}


def write_grid_tables(output: Path, predictions, replicates):
    write_csv(output / "error_breakdowns.csv", list(error_breakdowns(predictions)))
    folds = list(feature_pairs(predictions))
    pairs = list(checkpoint_pairs(folds))
    write_csv(output / "paired_predictions.csv", folds)
    write_csv(output / "paired_checkpoints.csv", pairs)
    write_csv(output / "paired_summary.csv", list(paired_summary(pairs, replicates)))


def write_schedule_comparison(output: Path, predictions):
    groups = defaultdict(dict)
    for row in predictions:
        if row["method"] == "ridge" and row["signals"] == "loss+weights":
            key = checkpoint_key(row)
            if row["protocol"] in groups[key]:
                raise ValueError(f"Duplicate schedule prediction for {key}")
            groups[key][row["protocol"]] = row
    shared, irregular = PROTOCOLS
    plan = make_plan()
    targets = {("controlled", run["run_id"], f"step{step}"): (run["size"], step)
               for run in plan["full"] for step in plan["test_steps"]}
    if groups.keys() != targets.keys():
        raise ValueError("Schedule targets differ from the frozen cohort")
    counts = Counter(run["size"] for run in plan["full"])
    pairs = []
    runs = defaultdict(list)
    for key, group in groups.items():
        size, step = targets[key]
        required = (counts[size] - 1) * len(plan["shared_steps"])
        if group.keys() != set(PROTOCOLS) or any(int(r["calibration_n"]) != required for r in group.values()):
            raise ValueError(f"Incomplete equal-calibration schedule pairing for {key}")
        if any(r["size"] != size or int(r["step"]) != step or int(r["tokens"]) != step * plan["tokens_per_step"]
               or r["comparison"] != "controlled_paired_schedules" or r["fold"] != key[1] for r in group.values()):
            raise ValueError(f"Incorrect frozen schedule metadata for {key}")
        pairs.append(paired_row(group[irregular], group[shared]) | {"comparison": group[shared]["comparison"],
                     "protocol": "paired_schedule_difference", "baseline": irregular, "candidate": shared,
                     "paired_prediction_rows": 1})
        runs[size, key[1]].append(pairs[-1])
    summary = list(paired_summary(pairs, BOOTSTRAP_REPLICATES))
    primary = next(row for row in summary if row["metric"] == "absolute_log10_error_reduction")
    write_csv(output / "paired_schedule_checkpoints.csv", pairs)
    write_csv(output / "paired_schedule_trajectories.csv", [
        {"size": size, "trajectory": name, "checkpoints": len(rows)} |
        {field: float(np.mean([r[field] for r in rows])) for field in GAIN_FIELDS}
        for (size, name), rows in runs.items()])
    write_csv(output / "paired_schedule_summary.csv", summary)
    write_json(output / "paired_schedule_decision.json", primary | {"margin_log10_mae": PRACTICAL_MARGIN,
               "meets_prespecified_margin": primary["ci_low"] > PRACTICAL_MARGIN})
