"""Do the extrapolation failures persist with all-entry weight moments?"""
import argparse
import hashlib
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from threadpoolctl import threadpool_limits

from .analysis import WEIGHTS
from .study import read_csv, require_fresh_output, write_csv, write_json
from .temporal_generalization import archive, predict, splits

OBSERVATIONS = Path("results/literature-audit/symmetry/observables.csv")


def trimmed_mean(values):
    """Mean over exactly the middle half of the empirical mass."""
    n = len(values)
    if not n:
        raise ValueError("Empty trajectory set")
    return sum(value * max(0, min(i + 1, .75 * n) - max(i, .25 * n))
               for i, value in enumerate(sorted(values))) / (.5 * n)


def replace_statistics(rows, measured):
    by_id = {r["checkpoint_id"]: r for r in measured}
    if (len(by_id) != len(measured) or len(by_id) != len(rows)
            or set(by_id) != {r["checkpoint_id"] for r in rows}):
        raise ValueError("Expected one symmetry measurement per checkpoint")
    result = []
    for r in rows:
        obs = by_id[r["checkpoint_id"]]
        for name in WEIGHTS:
            if not math.isclose(float(r[name]), float(obs["original_sampled_" + name]), abs_tol=1e-12, rel_tol=0):
                raise ValueError("Archived sampled statistics changed")
        result.append(r | {k: float(obs["original_exact_" + k]) for k in WEIGHTS})
    return result


def compare(rows, measured):
    results = []
    for kind, panel in (("sampled", rows), ("all_entries", replace_statistics(rows, measured))):
        for fold, _ in splits(panel):
            if fold is None or fold.protocol not in ("diagnostic", "forward20", "forward40"):
                continue
            if fold.protocol != "diagnostic" and fold.schedule != "restricted":
                continue
            for signal in ("loss", "weights", "loss+weights"):
                if kind == "all_entries" and signal == "loss":
                    continue
                _, estimates = predict(fold.train, fold.test, "ridge", signal)
                for target, (p, status) in zip(fold.test, estimates, strict=True):
                    if status != "ok":
                        raise ValueError("Missing regression prediction")
                    results.append({"protocol": fold.protocol, "schedule": fold.schedule,
                                    "signals": signal, "statistics": kind if signal != "loss" else "none",
                                    "trajectory": fold.target, "checkpoint_id": target["checkpoint_id"],
                                    "predicted_log10_tokens": p, "error": p - math.log10(target["train_tokens"])})
    return results


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in ("protocol", "schedule", "signals", "statistics"))].append(r)
    for (protocol, schedule, signal, kind), group in groups.items():
        by_run = defaultdict(list)
        for r in group:
            by_run[r["trajectory"]].append(abs(r["error"]))
        errors = [mean(values) for values in by_run.values()]
        yield {"protocol": protocol, "schedule": schedule, "signals": signal, "statistics": kind,
               "n": len(group), "trajectories": len(errors),
               "hits": sum(math.log10(.7) <= r["error"] <= math.log10(1.3) for r in group),
               "checkpoint_factor": 10**mean(abs(r["error"]) for r in group),
               "trajectory_mean_mae": mean(errors), "trajectory_iqm_mae": trimmed_mean(errors),
               "trajectory_iqm_factor": 10**trimmed_mean(errors),
               **{f"trajectories_above_{k}x": sum(e > np.log10(k) for e in errors) for k in (2, 5, 10)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    require_fresh_output(output)
    with threadpool_limits(limits=1):
        estimates = compare(archive(), read_csv(OBSERVATIONS))
    write_csv(output / "predictions.csv", estimates)
    write_csv(output / "summary.csv", list(summarize(estimates)))
    write_json(output / "run.json", {"status": "exploratory", "observations": OBSERVATIONS.as_posix(),
                                     "sha256": hashlib.sha256(OBSERVATIONS.read_bytes()).hexdigest()})
