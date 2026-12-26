"""Independently reconstruct the paired deletion experiments from local input tables."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import time

from verify_observations import COLUMNS, ridge
import numpy as np


def read(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def cohorts():
    pilot = read("results/features.csv")
    standard = read("results/pythia-standard-seeds/features.csv")
    measurements = {r["checkpoint_id"]: r for r in read("results/controlled-history/features.csv")}
    local = [r | measurements[r["checkpoint_id"]] for r in read("results/controlled-history/ground_truth.csv")
             if r["role"] == "primary"]
    pythia, decide = ([r for r in pilot if r["family"] == f and r["role"] == "primary"]
                      for f in ("pythia", "datadecide"))
    early = [r for r in pilot if r["family"] == "pythia" and int(r["step"]) <= 3000]
    yield "pilot", "transfer_early", early, decide
    yield "pilot", "transfer_full", pythia, decide
    for name, rows in (("pythia", pythia), ("datadecide", decide)):
        yield "pilot", name + "_size_holdout", rows, rows
    for name in ("seed_holdout", "seed_step_holdout", "size_holdout"):
        yield "standard", name, standard, standard
    for name in ("irregular_grid_holdout", "size_holdout"):
        yield "controlled", name, local, local


def verify(folder):
    start = time.perf_counter()
    actual = {}
    for p in read(folder / "predictions.csv"):
        key = tuple(p[k] for k in ("panel", "protocol", "scheme", "omitted", "signals", "trajectory", "ref"))
        if key in actual:
            raise ValueError(f"Duplicate forecast {key}")
        actual[key] = p
    differences = []
    for panel, protocol, sources, targets in cohorts():
        columns = ("validation_nll", *COLUMNS[1:]) if panel == "controlled" else COLUMNS
        variants = {"none": (), "loss": columns[:1], "weights": columns[1:], "loss+weights": columns}
        if panel == "pilot":
            variants.update({"loss+weights:without_rms": columns[:1] + columns[2:],
                             "loss+weights:without_kurtosis": columns[:-1]})
        for scheme in (["trajectory"] if panel == "pilot" else ["trajectory", "seed"]):
            def block(r):
                return r["trajectory"] if scheme == "trajectory" else r["trajectory"].split("-seed")[-1]

            for omitted in sorted({block(r) for r in sources}):
                candidates = [r for r in sources if block(r) != omitted]
                groups = defaultdict(list)
                for t in targets:
                    if block(t) == omitted:
                        continue
                    size = t["parameters"] if not protocol.startswith("transfer") else None
                    held = t["trajectory"] if "seed" in protocol or "irregular" in protocol else None
                    position = t["train_tokens"] if protocol == "seed_step_holdout" else None
                    groups[size, held, position].append(t)
                for (size, held, position), test in groups.items():
                    train = candidates
                    if held:
                        train = [r for r in train if r["parameters"] == size and r["trajectory"] != held
                                 and r["train_tokens"] != position]
                    elif size:
                        train = [r for r in train if r["parameters"] != size]
                    names = {r["trajectory"] for r in train}
                    for variant, cols in variants.items():
                        if cols:
                            residuals, _, _ = ridge(train, test, cols)
                        else:
                            center = np.median(np.log10([int(r["train_tokens"]) for r in train]))
                            residuals = center - np.log10([int(r["train_tokens"]) for r in test])
                        for row, residual in zip(test, residuals, strict=True):
                            key = panel, protocol, scheme, omitted, variant, row["trajectory"], row["ref"]
                            p = actual.pop(key)
                            if (p["tokens"] != row["train_tokens"] or int(p["calibration_n"]) != len(train)
                                    or set(p["calibration_trajectories"].split("|")) != names):
                                raise ValueError(f"Exposure or calibration differs for {key}")
                            error = abs(float(p["log10_residual"]) - residual)
                            if not error <= 1e-10:
                                raise ValueError(f"Residual differs for {key} by {error}")
                            differences.append(error)
    if actual:
        raise ValueError("Unexpected additional predictions")
    report = {"predictions_checked": len(differences), "max_absolute_log10_residual_difference": max(differences),
              "tolerance": 1e-10, "seconds": round(time.perf_counter() - start, 3)}
    with (folder / "verification.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    verify(parser.parse_args().folder)
