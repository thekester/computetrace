"""Paired deletion sensitivity with full recalibration on archived checkpoints."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from .analysis import Fold, SIGNALS, make_folds, make_grid_folds, predictions_for
from .controlled_data import sha256_file
from .grid import CONTROLLED_FEATURES, GRID_VARIANTS, controlled_rows
from .grid_reporting import checkpoint_key, error_columns, score_group
from .study import read_csv, require_fresh_output, validate_exposure, write_csv, write_json

ROOT = Path("results")
INPUTS = (ROOT / "features.csv", ROOT / "pythia-standard-seeds/features.csv",
          ROOT / "controlled-history/features.csv", ROOT / "controlled-history/ground_truth.csv")
ARCHIVES = (ROOT / "v0.2/predictions.csv", ROOT / "checkpoint-grid-evaluation/predictions.csv",
            ROOT / "checkpoint-grid-evaluation-irregular/predictions.csv")
PILOT = ("pythia_size_holdout", "datadecide_size_holdout", "transfer_early", "transfer_full")
ABLATIONS = ("loss+weights:without_rms", "loss+weights:without_kurtosis")
PANELS = ("pilot", "standard", "controlled")
STUDIES = (PILOT, ("seed_holdout", "seed_step_holdout", "size_holdout"), ("irregular_grid_holdout", "size_holdout"))
PILOT_VARIANTS = GRID_VARIANTS + tuple(("ridge", name) for name in ABLATIONS)
SCORES = ("log10_mae", "geometric_error_factor", "within_30_fraction", "above_2x_fraction",
          "above_10x_fraction", "median_error_factor")


def unit(row, scheme):
    if scheme == "trajectory":
        return row["trajectory"]
    if scheme == "seed":
        return str(row.get("seed") or row["trajectory"].rsplit("-seed", 1)[1])
    raise ValueError(f"Unknown deletion scheme {scheme}")


def delete_block(folds, scheme, omitted):
    reduced = []
    for fold in folds:
        test = [r for r in fold.test if unit(r, scheme) != omitted]
        if test:
            train = [r for r in fold.train if unit(r, scheme) != omitted]
            reduced.append(Fold(fold.protocol, fold.name, train, test))
    if not reduced:
        raise ValueError("Deletion removed every test trajectory")
    return reduced


def score_folds(folds):
    results = []
    for fold in folds:
        variants = PILOT_VARIANTS if fold.protocol in PILOT else GRID_VARIANTS
        panels = SIGNALS
        if fold.test[0]["family"] == "controlled":
            panels = SIGNALS | {"loss": ("validation_nll",), "loss+weights": CONTROLLED_FEATURES}
        sources = sorted({r["trajectory"] for r in fold.train})
        info = {"calibration_trajectories": "|".join(sources), "calibration_n": len(fold.train)}
        for p in predictions_for(fold, variants=variants, feature_panels=panels):
            results.append(info | {k: p[k] for k in (
                "protocol", "fold", "family", "trajectory", "ref", "method", "signals", "tokens",
                "predicted_log10_tokens", "predicted_tokens", "predicted_over_reference",
                "log10_residual", "absolute_log10_residual")} | error_columns(p["log10_residual"]))
    return results


def identity(p):
    return p["protocol"], p["fold"], checkpoint_key(p), p["method"], p["signals"], int(p["tokens"])


def compare(fixed, refit):
    left = {identity(p): p for p in fixed}
    right = {identity(p): p for p in refit}
    if not left or left.keys() != right.keys() or len(left) != len(fixed) or len(right) != len(refit):
        raise ValueError("Expected complete paired predictions on identical test targets")
    results = []
    for name in sorted({p["signals"] for p in refit}):
        record = {"signals": name, "affected_checkpoints": sum(
            p["calibration_n"] != left[key]["calibration_n"] for key, p in right.items() if p["signals"] == name)}
        for label, rows in (("fixed", fixed), ("refit", refit)):
            subset = [p for p in rows if p["signals"] == name]
            score = score_group(subset)
            if score["checkpoints"] != len(subset):
                raise ValueError("Repeated targets in a deletion condition")
            record.update({k: score[k] for k in ("checkpoints", "trajectories")})
            record.update({label + "_" + ("factor" if k == "geometric_error_factor" else k): score[k] for k in SCORES})
            by_run = defaultdict(list)
            for p in subset:
                by_run[p["family"], p["trajectory"]].append(p["absolute_log10_residual"])
            record[label + "_macro_log10_mae"] = np.mean([np.mean(group) for group in by_run.values()])
        record["delta_log10_mae"] = record["refit_log10_mae"] - record["fixed_log10_mae"]
        record["delta_within_30"] = record["refit_within_30_fraction"] - record["fixed_within_30_fraction"]
        results.append(record)
    return results


def contrasts(scores):
    rows = {r["signals"]: r for r in scores}
    for baseline, candidate in (("loss", "loss+weights"), ("weights", "loss+weights"),
                                ("none", "loss+weights"), *(("loss+weights", s) for s in ABLATIONS)):
        if candidate not in rows:
            continue
        a, b = rows[baseline], rows[candidate]
        record = {"baseline": baseline, "candidate": candidate,
                  "checkpoints": a["checkpoints"], "trajectories": a["trajectories"]}
        for fit in ("fixed", "refit"):
            for metric, direction in (("log10_mae", 1), ("macro_log10_mae", 1), ("within_30_fraction", -1)):
                key = f"{fit}_{metric}"
                record[key + "_gain"] = direction * (a[key] - b[key])
        yield record


def check_archive(archive, protocol, base):
    variants = PILOT_VARIANTS if protocol in PILOT else GRID_VARIANTS
    selected = [p for p in archive if p["protocol"] == protocol and (p["method"], p["signals"]) in variants]
    expected = {identity(p): float(p["predicted_log10_tokens"]) for p in selected}
    if (not base or len(selected) != len(expected) or len(expected) != len(base)
            or expected.keys() != {identity(p) for p in base}):
        raise ValueError(f"Original panel differs from the archived test cases in {protocol}")
    errors = [abs(p["predicted_log10_tokens"] - expected[identity(p)]) for p in base]
    if not all(e <= 1e-12 for e in errors):
        raise ValueError(f"Archived prediction mismatch in {protocol}")
    return max(errors)


def groups():
    pilot, standard = (read_csv(path) for path in INPUTS[:2])
    local = controlled_rows(*INPUTS[2:])
    for rows in (pilot, standard, local):
        validate_exposure(rows)
    studies = defaultdict(list)
    for fold in make_folds(pilot):
        if fold.protocol in PILOT:
            studies[0, fold.protocol].append(fold)
    for index, rows in enumerate((standard, local), start=1):
        for case in make_grid_folds(rows):
            if case.fold.protocol in STUDIES[index]:
                studies[index, case.fold.protocol].append(case.fold)
    if studies.keys() != {(i, p) for i, protocols in enumerate(STUDIES) for p in protocols}:
        raise ValueError("Incomplete panel or protocol coverage")
    return studies


def run(output):
    require_fresh_output(output)
    start = time.perf_counter()
    archives = [read_csv(p) for p in ARCHIVES]
    predictions, scores, checks, gains = [], [], [], []
    for (index, protocol), folds in groups().items():
        panel = PANELS[index]
        base = score_folds(folds)
        error = check_archive(archives[index], protocol, base)
        checks.append({"panel": panel, "protocol": protocol, "predictions": len(base), "max_log10_difference": error})
        for scheme in (("trajectory",) if index == 0 else ("trajectory", "seed")):
            # Transfer keeps all DataDecide targets and varies only Pythia calibration histories.
            blocks = sorted({unit(r, scheme) for fold in folds for r in fold.train})
            for omitted in blocks:
                reduced = delete_block(folds, scheme, omitted)
                test = {checkpoint_key(r) for f in reduced for r in f.test}
                fixed = [p for p in base if checkpoint_key(p) in test]
                refit = score_folds(reduced)
                labels = {"panel": panel, "protocol": protocol, "scheme": scheme, "omitted": omitted}
                comparisons = compare(fixed, refit)
                scores.extend(labels | r for r in comparisons)
                gains.extend(labels | r for r in contrasts(comparisons))
                original = {identity(r): r for r in fixed}
                predictions.extend(labels | p | {
                    "fixed_log10_prediction": original[identity(p)]["predicted_log10_tokens"],
                    "fixed_calibration_n": original[identity(p)]["calibration_n"]}
                    for p in refit)
    write_csv(output / "predictions.csv", predictions)
    write_csv(output / "comparisons.csv", scores)
    write_csv(output / "contrasts.csv", gains)
    write_json(output / "run.json", {"status": "EXPLORATORY", "archive_checks": checks,
               "inputs": {p.as_posix(): sha256_file(p) for p in (*INPUTS, *ARCHIVES)},
               "refit_predictions": len(predictions), "threads": 1, "seconds": round(time.perf_counter() - start, 3)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args().output)
