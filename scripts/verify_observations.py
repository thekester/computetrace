"""Check four exploratory observations with a separate NumPy Ridge calculation."""

import argparse
import csv
from pathlib import Path
import sys
import io
import json
import os
import subprocess
import time

from reproduce_v01 import BASELINE, ROOT, THREAD_ENV

os.environ.update(THREAD_ENV)
import numpy as np


COLUMNS = (
    "wiki_bits_per_byte", "weight_rms", "weight_layer_rms_cv", "weight_last_first_rms",
    "weight_near_zero", "weight_skew", "weight_kurtosis",
)


def ridge(calibration, held_out, names):
    x = np.array([[float(row[name]) for name in names] for row in calibration])
    test = np.array([[float(row[name]) for name in names] for row in held_out])
    y = np.log10([int(row["train_tokens"]) for row in calibration])
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    location = x.mean(axis=0)
    z = (x - location) / scale
    z_test = (test - location) / scale
    centered = z - z.mean(axis=0)
    beta = np.linalg.solve(centered.T @ centered + np.eye(len(names)), centered.T @ (y - y.mean()))
    intercept = y.mean() - z.mean(axis=0) @ beta
    terms = z_test * beta
    prediction = intercept + terms.sum(axis=1)
    references = np.log10([int(row["train_tokens"]) for row in held_out])
    return prediction - references, z_test, terms


def main():
    start = time.perf_counter()
    text = subprocess.check_output(["git", "show", f"{BASELINE}:results/features.csv"], cwd=ROOT, encoding="utf-8")
    rows = list(csv.DictReader(io.StringIO(text)))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "cache" / "verification-reproduction")
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    early = [row for row in rows if row["family"] == "pythia" and int(row["step"]) <= 3000]
    pythia = [row for row in rows if row["family"] == "pythia" and row["role"] == "primary"]
    datadecide = [row for row in rows if row["family"] == "datadecide" and row["role"] == "primary"]
    transfer, transfer_z, transfer_terms = ridge(early, datadecide, COLUMNS)
    transfer_no_rms, _, _ = ridge(early, datadecide, tuple(name for name in COLUMNS if name != "weight_rms"))
    full, no_kurtosis = [], []
    case = {}
    for trajectory in sorted({row["trajectory"] for row in pythia}):
        train = [row for row in pythia if row["trajectory"] != trajectory]
        test = [row for row in pythia if row["trajectory"] == trajectory]
        errors, z, terms = ridge(train, test, COLUMNS)
        ablated, _, _ = ridge(train, test, tuple(name for name in COLUMNS if name != "weight_kurtosis"))
        full.extend(errors)
        no_kurtosis.extend(ablated)
        if trajectory == "pythia-31m":
            i = next(i for i, row in enumerate(test) if row["ref"] == "step30000")
            j = COLUMNS.index("weight_kurtosis")
            case = {"predicted_over_reference": float(10**errors[i]), "log10_residual": float(errors[i]),
                    "kurtosis_z": float(z[i, j]), "kurtosis_log10_contribution": float(terms[i, j])}
    factor = lambda errors: float(10**np.mean(np.abs(errors)))
    result = {
        "baseline_commit": BASELINE,
        "command": "uv run --offline --locked --no-sync python scripts/verify_observations.py",
        "arguments": sys.argv[1:],
        "implementation": "NumPy calibration-only standardization and centered regularized normal equations, alpha=1",
        "early_transfer": {"checkpoints": len(datadecide), "full_factor": factor(transfer),
                           "without_rms_factor": factor(transfer_no_rms),
                           "rms_test_z_min": float(transfer_z[:, 1].min()), "rms_test_z_max": float(transfer_z[:, 1].max()),
                           "rms_log10_contribution_min": float(transfer_terms[:, 1].min()),
                           "rms_log10_contribution_max": float(transfer_terms[:, 1].max())},
        "pythia_size_holdout": {"checkpoints": len(full), "full_factor": factor(full),
                                 "without_kurtosis_factor": factor(no_kurtosis)},
        "pythia_31m_step30000": case, "elapsed_seconds": round(time.perf_counter() - start, 3),
    }
    (output / "independent_verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
