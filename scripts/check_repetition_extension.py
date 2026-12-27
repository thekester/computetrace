"""Recompute the four-condition predictions with NumPy and audit prefix sharing."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from computetrace.analysis import WEIGHTS
from computetrace.study import read_csv


def observations(folder):
    features = {r["checkpoint_id"]: r for r in read_csv(folder / "features.csv")}
    truth = read_csv(folder / "ground_truth.csv")
    if len(features) != len(truth) or set(features) != {r["checkpoint_id"] for r in truth}:
        raise ValueError(f"{folder} has an inconsistent feature join")
    return [r | features[r["checkpoint_id"]] for r in truth]


def check(pilot, extension, scored):
    calibration = [r for r in observations(Path("results/controlled-history")) if r["size"] == "1m"]
    tests = observations(pilot) + observations(extension)
    predictions = read_csv(scored / "predictions.csv")
    found = {(r["checkpoint_id"], r["signals"]): r for r in predictions}
    if (len(calibration), len(tests), len(predictions), len(found)) != (75, 160, 480, 480):
        raise ValueError("Unexpected calibration, target or prediction count")
    lookup = {}
    loss = ("validation_nll",)
    panels = {"loss": loss, "weights": WEIGHTS, "loss+weights": loss + WEIGHTS}
    for r in tests:
        key = int(r["seed"]), int(r["trajectory"].split("-")[1][:-1]), int(r["step"])
        if key in lookup:
            raise ValueError("Repeated checkpoint")
        lookup[key] = r
        for signal in panels:
            estimate = found[r["checkpoint_id"], signal]
            actual = tuple(int(estimate[field]) for field in ("seed", "passes", "step", "train_tokens", "source_positions"))
            if actual != (*key, 4096 * key[2], min(4096 * key[2], 9994240 // key[1])):
                raise ValueError("Exposure mismatch")

    # The first common target prefix ends after the shorter stream's first pass.
    identical, compared = 0, 0
    for seed in range(64101, 64106):
        for a, b in combinations((1, 2, 5, 10), 2):
            for step in (61, 122, 244, 488, 732, 1220, 1708, 2440):
                if step * b <= 2440:
                    left, right = lookup[seed, a, step], lookup[seed, b, step]
                    compared += 1
                    identical += all(left[k] == right[k] for k in loss + WEIGHTS)
    print(f"Identical pre-wrap feature vectors: {identical}/{compared} paired comparisons")

    errors = []
    y = np.log10([int(r["train_tokens"]) for r in calibration])
    for name, features in panels.items():
        x, q = (np.array([[float(r[k]) for k in features] for r in data]) for data in (calibration, tests))
        z = (x - x.mean(0)) / x.std(0)
        coef = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ (y - y.mean()))
        expected = y.mean() + ((q - x.mean(0)) / x.std(0)) @ coef
        observed = [float(found[r["checkpoint_id"], name]["predicted_log10_tokens"]) for r in tests]
        np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-10)
        errors.extend(abs(expected - observed))
    print(f"Verified {len(errors)} predictions, max log10 discrepancy {max(errors):.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("results/repetition-data"))
    parser.add_argument("--extension", type=Path, default=Path("results/repetition-extension-data"))
    parser.add_argument("--scores", type=Path, default=Path("results/repetition-extension"))
    args = parser.parse_args()
    check(args.pilot, args.extension, args.scores)
