"""Exhaustive fixed calibration schedules on the archived standard Pythia panel."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import time

import numpy as np
from sklearn.isotonic import IsotonicRegression
from threadpoolctl import threadpool_limits

from .analysis import Fold, LOSS, SIGNALS, WEIGHTS, make_folds
from .controlled_data import sha256_file
from .estimators import feature_matrix, make_estimator
from .grid_reporting import (checkpoint_key, checkpoint_pairs, error_breakdowns, error_columns,
                             paired_row, paired_summary, score_group)
from .study import load_manifest, read_csv, require_fresh_output, validate_exposure, write_csv, write_json

STEPS = (1000, 3000, 10000, 30000, 100000, 143000)
SCHEDULES = tuple(s for k in (3, 5, 6) for s in combinations(STEPS, k))
FEATURES = Path("results/pythia-standard-seeds/features.csv")
MANIFEST = Path("configs/pythia-standard-seeds.csv")
ARCHIVE = Path("results/checkpoint-grid-evaluation/predictions.csv")
PANELS = ("loss", "weights", "loss+weights")
CONTRASTS = (("loss", "loss+weights"), ("weights", "loss+weights"),
             ("loss", "isotonic_loss"), ("isotonic_loss", "loss+weights"))


def fixed_folds(rows):
    validate_exposure(rows)
    expected = {tuple(str(value) for value in vars(item).values()) for item in load_manifest(MANIFEST)}
    observed = {tuple(str(row[key]) for key in ("family", "trajectory", "repo", "ref", "step", "train_tokens",
                                                 "role", "revision")) for row in rows}
    if expected != observed or len(rows) != 54:
        raise ValueError("Expected the complete pinned 54-checkpoint standard Pythia panel")
    for base in make_folds(rows):
        if base.protocol != "standard_seed_holdout":
            continue
        for schedule in SCHEDULES:
            calibration = [r for r in base.train if int(r["step"]) in schedule]
            if Counter(int(r["step"]) for r in calibration) != Counter({step: 2 for step in schedule}):
                raise ValueError("Incomplete fixed schedule")
            name = base.name + "@" + "-".join(map(str, schedule))
            yield schedule, Fold("fixed_calibration", name, calibration, base.test)


def predict_batch(train, observations):
    """Fit once per method. Test rows need only loss and the six weight observables."""
    target = np.log10([int(r["train_tokens"]) for r in train])
    results = {"median": np.full(len(observations), np.median(target))}
    for panel in PANELS:
        names = SIGNALS[panel]
        model = make_estimator("ridge").fit(feature_matrix(train, names), target)
        results[panel] = model.predict(feature_matrix(observations, names))
    monotone = IsotonicRegression(increasing=False, out_of_bounds="clip")
    monotone.fit(feature_matrix(train, LOSS).ravel(), target)
    results["isotonic_loss"] = monotone.predict(feature_matrix(observations, LOSS).ravel())
    if not all(np.isfinite(logs).all() for logs in results.values()):
        raise ValueError("Nonfinite fixed calibration prediction")
    return results


def evaluate(rows):
    predictions, membership = [], []
    for schedule, fold in fixed_folds(rows):
        # Only the evaluator can inspect test labels. All six estimates precede support classification.
        inputs = [{k: row[k] for k in LOSS + WEIGHTS} for row in fold.test]
        logs = predict_batch(fold.train, inputs)
        losses = feature_matrix(fold.train, LOSS).ravel()
        identity = {"protocol": fold.protocol, "fold": fold.name, "calibration_steps": len(schedule),
                    "schedule": "-".join(map(str, schedule)), "calibration_n": len(fold.train)}
        for split, group in (("calibration", fold.train), ("test", fold.test)):
            membership.extend(identity | {"split": split, "trajectory": r["trajectory"], "ref": r["ref"],
                                           "revision": r["revision"]} for r in group)
        for i, row in enumerate(fold.test):
            step, tokens = int(row["step"]), int(row["train_tokens"])
            region = "shared" if step in schedule else (
                "interior" if schedule[0] < step < schedule[-1] else "boundary")
            loss = float(inputs[i][LOSS[0]])
            for panel, values in logs.items():
                residual = float(values[i] - np.log10(tokens))
                method = {"median": "median", "isotonic_loss": "isotonic"}.get(panel, "ridge")
                predictions.append(identity | {
                    "family": row["family"], "trajectory": row["trajectory"], "ref": row["ref"],
                    "size": int(row["parameters"]), "step": step, "tokens": tokens,
                    "region": region, "signals": panel, "method": method,
                    "loss_in_support": bool(losses.min() <= loss <= losses.max()),
                    "calibration_min_loss": losses.min(), "calibration_max_loss": losses.max(), "test_loss": loss,
                    "predicted_log10_tokens": values[i], "predicted_tokens": 10. ** float(values[i]),
                    "log10_residual": residual, "absolute_log10_residual": abs(residual),
                    **error_columns(residual)})
    return predictions, membership


def verify_archive(predictions):
    """The five- and six-step schedules reconstruct every historical control and joint prediction."""
    expected = {}
    for row in read_csv(ARCHIVE):
        protocol = row["protocol"]
        if protocol not in {"seed_holdout", "matched_step_control", "seed_step_holdout"}:
            continue
        omitted = {"seed_holdout": 0, "seed_step_holdout": int(row["tokens"]),
                   "matched_step_control": int(row["control_removed_tokens"] or 0)}[protocol]
        panel = "median" if row["method"] == "median" else row["signals"]
        key = checkpoint_key(row), omitted, panel
        if key in expected:
            raise ValueError("Duplicate historical comparison")
        expected[key] = float(row["predicted_log10_tokens"])
    errors = []
    for row in predictions:
        if row["calibration_steps"] == 3 or row["method"] == "isotonic":
            continue
        missing = set(STEPS) - set(map(int, row["schedule"].split("-")))
        key = checkpoint_key(row), next(iter(missing), 0) * 2097152, row["signals"]
        if key not in expected:
            raise ValueError(f"No historical counterpart for {key}")
        errors.append(abs(expected.pop(key) - row["predicted_log10_tokens"]))
    if expected or len(errors) != 1512 or max(errors) > 1e-12:
        raise ValueError("Fixed fits disagree with archived predictions")
    return {"verified_predictions": len(errors), "maximum_absolute_log10_difference": max(errors)}


def summarize(rows, output):
    grouped, schedules = defaultdict(list), defaultdict(list)
    for row in rows:
        k, region = row["calibration_steps"], row["region"]
        labels = ["all", region]
        if region != "shared":
            labels.append("unseen")
        for label in labels:
            grouped[k, label].append(row)
        schedules[row["schedule"], row["signals"]].append(row)
    summaries, contrasts, breakdowns = [], [], []
    for (k, label), group in grouped.items():
        name = f"{k}_steps_{label}"
        panels, paired = defaultdict(list), defaultdict(dict)
        for row in group:
            panels[row["signals"]].append(row)
            match = paired[row["fold"], checkpoint_key(row)]
            if row["signals"] in match:
                raise ValueError("Duplicate schedule prediction")
            match[row["signals"]] = row
        breakdowns.extend(error_breakdowns([r | {"comparison": name} for r in group]))
        for panel, predictions in panels.items():
            support = [r for r in predictions if r["loss_in_support"]]
            scores = score_group(predictions)
            summaries.append({"comparison": name, "signals": panel, **scores,
                              "loss_supported_rows": len(support),
                              "loss_supported_checkpoints": len({checkpoint_key(r) for r in support}),
                              "conditional_factor": score_group(support)["geometric_error_factor"] if support else None})
        for (fold, _), matches in paired.items():
            if matches.keys() != {"median", "isotonic_loss", *PANELS}:
                raise ValueError("Incomplete fixed-schedule pairing")
            for base, candidate in CONTRASTS:
                contrasts.append(paired_row(matches[base], matches[candidate]) | {
                    "comparison": name, "protocol": "fixed_calibration", "fold": fold,
                    "baseline": base, "candidate": candidate})
    pairs = list(checkpoint_pairs(contrasts))
    write_csv(output / "summary.csv", summaries)
    write_csv(output / "error_breakdowns.csv", breakdowns)
    write_csv(output / "schedules.csv", [{"schedule": schedule, "signals": panel,
              "calibration_steps": group[0]["calibration_steps"], **score_group(group)}
              for (schedule, panel), group in schedules.items()])
    write_csv(output / "paired_checkpoints.csv", pairs)
    write_csv(output / "paired_summary.csv", list(paired_summary(pairs, 20_000)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    require_fresh_output(out)
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        rows, membership = evaluate(read_csv(FEATURES))
        checks = verify_archive(rows)
        write_csv(out / "predictions.csv", rows)
        write_csv(out / "membership.csv", membership)
        summarize(rows, out)
    write_json(out / "run.json", checks | {"status": "EXPLORATORY", "prediction_rows": len(rows),
               "trajectories": 9, "checkpoints": 54, "schedules": len(SCHEDULES), "threads": 1,
               "inputs": {p.as_posix(): sha256_file(p) for p in (MANIFEST, FEATURES, ARCHIVE)},
               "seconds": round(time.perf_counter() - start, 3)})


if __name__ == "__main__":
    main()
