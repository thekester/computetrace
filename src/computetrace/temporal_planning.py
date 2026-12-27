"""Exploratory design checks using only the 225 historical TinyStories observations."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t

from .study import read_csv, require_fresh_output, write_csv
from .temporal_generalization import PANELS, archive, predict


def proximity(rows):
    """Describe natural grid gaps, retaining every target exactly once per panel."""
    by_run = defaultdict(list)
    for row in rows:
        by_run[row["trajectory"]].append(row)
    bins = (0, 2, 5, 10, 20, 40, 100)
    results = []
    for target, test in by_run.items():
        train = [r for r in rows if r["trajectory"] != target and r["size"] == test[0]["size"]]
        for panel in PANELS:
            _, predictions = predict(train, test, "ridge", panel)
            for row, (logp, status) in zip(test, predictions, strict=True):
                if status != "ok":
                    raise ValueError("Missing full-range Ridge estimate")
                tokens = row["train_tokens"]
                nearest = min(train, key=lambda r: abs(r["train_tokens"] - tokens))
                offset = nearest["train_tokens"] - tokens
                upper = next(b for b in bins if 100 * abs(offset) <= b * tokens)
                results.append({"checkpoint_id": row["checkpoint_id"], "trajectory": target, "signals": panel,
                                "nearest_id": nearest["checkpoint_id"], "offset_fraction": offset / tokens,
                                "upper_percent": upper, "log10_error": logp - np.log10(tokens)})
    summary = []
    for panel in PANELS:
        for b in bins:
            subset = [r for r in results if r["signals"] == panel and r["upper_percent"] == b]
            summary.append({"signals": panel, "upper_percent": b, "n": len(subset),
                            "trajectories": len({r["trajectory"] for r in subset}),
                            "log10_mae": np.mean([abs(r["log10_error"]) for r in subset]) if subset else None})
    return results, summary


def simulate_power(predictions):
    """Plan a separate paired study with a fixed calibration and new seed blocks."""
    losses = defaultdict(dict)
    for row in predictions:
        if (row["protocol"], row["schedule"], row["method"]) == ("diagnostic", "restricted", "ridge"):
            key = row["seed"], row["size"], row["checkpoint_id"]
            losses[key][row["signals"]] = abs(float(row["signed_log10_error"]))
    effects = defaultdict(list)
    for (seed, size, _), pair in losses.items():
        effects[seed, size].append(pair["loss"] - pair["loss+weights"])
    if len(losses) != 47 or len(effects) != 15:
        raise ValueError("Expected the archived diagnostic")
    seeds = sorted({seed for seed, _ in effects})
    blocks = [{"seed": seed, "log10_mae_gain": np.mean([
        np.mean(effects[seed, size]) for size in ("1m", "5m", "10m")])} for seed in seeds]
    sd = np.std([b["log10_mae_gain"] for b in blocks], ddof=1)
    rng = np.random.default_rng(433)
    simulations = []
    for n in (5, 8, 12, 16, 24, 32, 48):
        draws = rng.standard_normal((20000, n))
        means = draws.mean(axis=1)
        widths = t.ppf(.975, n - 1) * draws.std(axis=1, ddof=1) / np.sqrt(n)
        for multiplier in (1, 2):
            for effect in (0., .02):
                detected = means + effect / (sd * multiplier) > widths
                simulations.append({"seed_blocks": n, "test_trajectories": 3 * n, "pilot_sd": sd,
                                    "sd_multiplier": multiplier, "assumed_gain": effect, "draws": len(draws),
                                    "probability_positive_lower_bound": detected.mean()})
    return blocks, simulations


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require_fresh_output(args.output)
    points, summary = proximity(archive())
    blocks, power = simulate_power(read_csv(args.predictions))
    for name, table in (("nearest", points), ("gaps", summary), ("blocks", blocks), ("power", power)):
        write_csv(args.output / f"{name}.csv", table)
