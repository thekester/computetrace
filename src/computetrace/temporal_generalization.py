"""Retrospective temporal holdouts on the archived TinyStories trajectories."""
import argparse
import hashlib
import json
import math
import platform
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression
from threadpoolctl import threadpool_limits

from .analysis import WEIGHTS
from .estimators import feature_matrix, make_estimator
from .grid import controlled_rows
from .learning_curves import fit_power, invert_power
from .numerics import from_log10
from .study import require_fresh_output, validate_exposure, write_csv, write_json

ARCHIVE = Path("results/controlled-history")
PLAN = Path("configs/controlled-history.json")
HASHES = {
    ARCHIVE / "features.csv": "c4125183a309bf9f53241857f2a3b0aa98db2d57d961a22d51ca43650f663aff",
    ARCHIVE / "ground_truth.csv": "fb962c7421c5cbcd9d986a27d65840540e1faaa794dce883f497dd15795a5276",
    PLAN: "34a444ef4d8c165d32fde85c46d8a2775221183b3d767ff81c7ce1b90657cd34",
}
LOSS = ("validation_nll",)
PANELS = {"loss": LOSS, "weights": WEIGHTS, "loss+weights": LOSS + WEIGHTS}
VARIANTS = [("median", "none")] + [
    (method, panel) for method in ("ridge", "ridge_robust", "bayesian_ridge") for panel in PANELS
] + [(method, "loss") for method in ("isotonic", "log_log", "power", "power_constrained")]


def archive():
    for path, digest in HASHES.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Expected archived input: {path}")
    rows = controlled_rows(ARCHIVE / "features.csv", ARCHIVE / "ground_truth.csv", require_primary=True)
    plan = json.loads(PLAN.read_bytes())
    validate_exposure(rows)
    schedules = {r["run_id"]: r for r in plan["full"]}
    expected = {(name, step) for name, run in schedules.items() for step in run["checkpoint_steps"]}
    if {(r["trajectory"], int(r["step"])) for r in rows} != expected or len(rows) != 225:
        raise ValueError("Incomplete trajectory panel")
    for row in rows:
        run = schedules[row["trajectory"]]
        for field in ("step", "seed", "train_tokens"):
            row[field] = int(row[field])
        if (row["size"] != run["size"] or row["seed"] != run["seed"]
                or row["train_tokens"] != row["step"] * plan["tokens_per_step"]):
            raise ValueError("Inconsistent schedule or exposure")
        row["planned_tokens"] = run["max_steps"] * plan["tokens_per_step"]
    return rows


@dataclass
class Fold:
    protocol: str
    schedule: str
    target: str
    train: list
    test: list
    cutoff: int
    upper: int

    def __post_init__(self):
        if not self.test:
            raise ValueError("Empty test window")
        if not self.train:
            return  # Empty calibration is recorded in the split audit.
        if (any(r["trajectory"] != self.target for r in self.test)
                or any(r["trajectory"] == self.target for r in self.train)
                or len({(r["size"], r["parameters"]) for r in self.train + self.test}) != 1
                or {r["checkpoint_id"] for r in self.train} & {r["checkpoint_id"] for r in self.test}):
            raise ValueError("Trajectory leakage or inconsistent model size")
        if self.schedule == "restricted":
            reverse = self.protocol == "reverse60"
            if (any((r["train_tokens"] <= self.cutoff) == reverse for r in self.train)
                    or any((r["train_tokens"] <= self.cutoff) != reverse
                           or r["train_tokens"] > self.upper for r in self.test)):
                raise ValueError("Temporal overlap")


def windows(budget):
    yield "diagnostic", 1000 * 4096, budget
    for percent in (20, 40, 60, 80):
        cutoff = budget * percent // 100
        yield f"forward{percent}", cutoff, budget
        yield f"rolling{percent}", cutoff, budget * (percent + 20) // 100
    yield "reverse60", budget * 40 // 100, budget


def splits(rows):
    runs = defaultdict(list)
    for row in sorted(rows, key=lambda r: (r["trajectory"], r["train_tokens"])):
        runs[row["trajectory"]].append(row)
    for target, held in runs.items():
        sources = [run for name, run in runs.items() if name != target and run[0]["size"] == held[0]["size"]]
        if len(sources) < 2:
            raise ValueError("Insufficient independent calibration trajectories")
        for protocol, cutoff, upper in windows(held[0]["planned_tokens"]):
            reverse = protocol == "reverse60"
            test = [r for r in held if (r["train_tokens"] <= cutoff) == reverse and r["train_tokens"] <= upper]
            if not test:
                yield None, {"target": target, "protocol": protocol, "schedule": "all",
                             "cutoff": cutoff, "upper": upper, "test_n": 0, "status": "empty_test"}
                continue
            restricted, matched = [], []
            for run in sources:
                available = [r for r in run if (r["train_tokens"] <= cutoff) != reverse]
                n = len(available)
                restricted.extend(available)
                if protocol == "diagnostic":
                    matched.extend(run[len(run) - n:])
                elif n:
                    # Spread the same count per source over its full observed range.
                    indices = np.linspace(0, len(run) - 1, n).round().astype(int)
                    matched.extend(run[i] for i in indices)
            arms = {"restricted": restricted, "late" if protocol == "diagnostic" else "spread": matched}
            if protocol == "diagnostic":
                arms["full"] = [r for run in sources for r in run]
            for schedule, train in arms.items():
                fold = Fold(protocol, schedule, target, train, test, cutoff, upper)
                enough = len(train) >= 8 and len({r["trajectory"] for r in train}) >= 2
                yield fold if enough else None, {
                    "target": target, "protocol": protocol, "schedule": schedule,
                    "cutoff": cutoff, "upper": upper, "test_n": len(test), "calibration_n": len(train),
                    "status": "ok" if enough else "insufficient_calibration"}


def predict(train, test, method, panel):
    """Test rows may contain only the observable columns."""
    tokens = np.array([r["train_tokens"] for r in train], float)
    y = np.log10(tokens)
    fit = {"fit_status": "ok"}
    if method == "median":
        values = np.full(len(test), np.median(y))
    else:
        x, query = (feature_matrix(records, PANELS[panel]) for records in (train, test))
        if method in ("power", "power_constrained"):
            fit = fit_power(tokens, x[:, 0], constrained=method == "power_constrained")
            return fit, [invert_power(fit, v) for v in query[:, 0]]
        if method == "log_log" and (np.ptp(x) == 0 or np.min(x) <= 0):
            return {"fit_status": "unidentifiable"}, [(None, "unidentifiable")] * len(test)
        try:
            if method == "isotonic":
                curve = IsotonicRegression(increasing=False, out_of_bounds="clip")
                values = curve.fit(x[:, 0], y).predict(query[:, 0])
            elif method == "log_log":
                model = LinearRegression().fit(np.log10(x), y)
                values = np.full(len(query), np.nan)
                valid = query[:, 0] > 0
                if valid.any():
                    values[valid] = model.predict(np.log10(query[valid]))
            else:
                model = make_estimator(method).fit(x, y)
                values = model.predict(query)
        except (FloatingPointError, np.linalg.LinAlgError, RuntimeError) as error:
            return {"fit_status": "fit_failed", "reason": str(error)}, [(None, "fit_failed")] * len(test)
    return fit, [(float(p), "ok") if np.isfinite(p) else (None, "nonfinite") for p in values]


def evaluate(rows, output=None):
    predictions, audit, membership, fits = [], [], [], []
    for fold, record in splits(rows):
        audit.append(record)
        if fold is None:
            continue
        key = {"protocol": fold.protocol, "schedule": fold.schedule, "target": fold.target}
        if output:
            for role, records in (("calibration", fold.train), ("test", fold.test)):
                membership.extend(key | {"split": role, "checkpoint_id": r["checkpoint_id"],
                                         "trajectory": r["trajectory"], "tokens": r["train_tokens"]} for r in records)
        maximum = max(r["train_tokens"] for r in fold.train)
        minimum = min(r["train_tokens"] for r in fold.train)
        for method, panel in VARIANTS:
            identity = key | {"method": method, "signals": panel}
            fit, estimates = predict(fold.train, fold.test, method, panel)
            fits.append(identity | fit)
            for row, (logp, status) in zip(fold.test, estimates, strict=True):
                tokens = row["train_tokens"]
                residual = None if logp is None else logp - math.log10(tokens)
                predictions.append(identity | {
                    "checkpoint_id": row["checkpoint_id"], "size": row["size"], "seed": row["seed"],
                    "step": row["step"], "tokens": tokens, "calibration_n": len(fold.train),
                    "min_train_tokens": minimum, "max_train_tokens": maximum, "ratio": tokens / maximum,
                    "status": status, "predicted_log10_tokens": logp,
                    "predicted_tokens": from_log10(logp) if logp is not None else None,
                    "signed_log10_error": residual,
                    "within_30": None if residual is None else int(math.log10(.7) <= residual <= math.log10(1.3)),
                })
    if output:
        for name, table in (("folds", audit), ("membership", membership), ("fits", fits), ("predictions", predictions)):
            write_csv(output / f"{name}.csv", table)
    return predictions


def main():
    from .temporal_reporting import summarize, paired, plot_ratios, ratio_scores
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    output = parser.parse_args().output
    require_fresh_output(output)
    rows = archive()
    with threadpool_limits(limits=1):
        estimates = evaluate(rows, output)
        write_csv(output / "summary.csv", summarize(estimates, by_size=True))
        write_csv(output / "paired.csv", paired(estimates))
        ratios = ratio_scores(estimates)
        write_csv(output / "ratios.csv", ratios)
        plot_ratios(output, ratios)
        sensitivity = []
        for seed in sorted({r["seed"] for r in rows}):
            reduced = evaluate([r for r in rows if r["seed"] != seed])
            sensitivity.extend({"omitted_seed": seed} | r for r in summarize(reduced))
        write_csv(output / "seed_deletions.csv", sensitivity)
    write_json(output / "run.json", {
        "status": "exploratory", "inputs": {p.as_posix(): h for p, h in HASHES.items()},
        "python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__,
        "scipy": scipy.__version__, "rows": len(rows), "predictions": len(estimates),
        "panels": PANELS, "bootstrap_draws": 20000, "bootstrap_seed": 433,
    })


if __name__ == "__main__":
    main()
