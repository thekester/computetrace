"""Trajectory-held-out and cross-family estimates of cumulative training tokens."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .study import atomic_text, write_csv

SIZE = ("log10_parameters",)
LOSS = ("wiki_bits_per_byte",)
WEIGHTS = (
    "weight_rms", "weight_layer_rms_cv", "weight_last_first_rms", "weight_near_zero",
    "weight_skew", "weight_kurtosis",
)
SIGNALS = {
    "size": SIZE,
    "loss": LOSS,
    "weights": WEIGHTS,
    "loss+weights": LOSS + WEIGHTS,
    "size+loss": SIZE + LOSS,
    "size+loss+weights": SIZE + LOSS + WEIGHTS,
}
PROTOCOLS = {
    "pythia_size_holdout": "Pythia size holdout",
    "datadecide_size_holdout": "DataDecide size holdout",
    "transfer_full": "Pythia → DataDecide, primary checkpoints",
    "transfer_early": "Pythia → DataDecide, early calibration",
    "personal": "Pythia → SLM-Tavenel, exploratory",
}


@dataclass(frozen=True)
class Fold:
    protocol: str
    name: str
    train: list[dict]
    test: list[dict]


def make_folds(rows: list[dict]):
    pythia = [row for row in rows if row["family"] == "pythia" and row["role"] == "primary"]
    datadecide = [row for row in rows if row["family"] == "datadecide" and row["role"] == "primary"]
    early = [row for row in rows if row["family"] == "pythia" and int(row["step"]) <= 3000]
    personal = [row for row in rows if row["family"] == "slm-tavenel"]

    for family, members in (("pythia", pythia), ("datadecide", datadecide)):
        trajectories = sorted({row["trajectory"] for row in members})
        if len(trajectories) < 2:
            continue
        for held_out in trajectories:
            train = [row for row in members if row["trajectory"] != held_out]
            test = [row for row in members if row["trajectory"] == held_out]
            yield Fold(f"{family}_size_holdout", held_out, train, test)
    if pythia and datadecide:
        yield Fold("transfer_full", "datadecide", pythia, datadecide)
    if early and datadecide:
        yield Fold("transfer_early", "datadecide", early, datadecide)
    if early and personal:
        yield Fold("personal", "slm-tavenel", early, personal)


def estimate(fold: Fold, method: str, feature_set: str) -> np.ndarray:
    log_tokens = np.log10([int(row["train_tokens"]) for row in fold.train])
    if method == "median":
        return np.full(len(fold.test), 10 ** float(np.median(log_tokens)))
    names = SIGNALS[feature_set]
    train = np.array([[float(row[name]) for name in names] for row in fold.train])
    test = np.array([[float(row[name]) for name in names] for row in fold.test])
    methods = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "linear": make_pipeline(StandardScaler(), LinearRegression()),
        "random_forest": RandomForestRegressor(n_estimators=256, min_samples_leaf=2, random_state=433),
    }
    prediction = methods[method].fit(train, log_tokens).predict(test)
    return 10**prediction


def predictions_for(fold: Fold):
    train_tokens = [int(row["train_tokens"]) for row in fold.train]
    lower, upper = min(train_tokens), max(train_tokens)
    variants = [("median", "none"), *(("ridge", name) for name in SIGNALS)]
    variants.extend((method, name) for method in ("linear", "random_forest") for name in ("loss", "loss+weights"))
    for method, name in variants:
        for row, value in zip(fold.test, estimate(fold, method, name), strict=True):
            observed = int(row["train_tokens"])
            flops = float(row["reference_flops"]) if row["reference_flops"] else None
            inferred_flops = 6 * int(row["parameters"]) * float(value) if flops is not None else None
            yield {
                "protocol": fold.protocol, "fold": fold.name, "method": method, "signals": name,
                "family": row["family"], "trajectory": row["trajectory"], "ref": row["ref"],
                "role": row["role"], "tokens": observed, "predicted_tokens": float(value),
                "train_min_tokens": lower, "train_max_tokens": upper, "within_train_range": lower <= observed <= upper,
                "reference_flops": flops, "predicted_flops": inferred_flops,
                "absolute_relative_compute_error": abs(inferred_flops / flops - 1) if flops else None,
            }


def metrics(predictions: list[dict]) -> dict:
    actual = np.array([row["tokens"] for row in predictions], dtype=float)
    predicted = np.array([row["predicted_tokens"] for row in predictions], dtype=float)
    log_actual, log_predicted = np.log10(actual), np.log10(predicted)
    errors = log_predicted - log_actual
    relative = abs(predicted / actual - 1)
    log_variance = np.sum((log_actual - log_actual.mean()) ** 2)
    varies = len(set(actual)) > 1
    has_ranks = varies and len(set(np.round(log_predicted, 12))) > 1
    compute_errors = [row["absolute_relative_compute_error"] for row in predictions
                      if row["absolute_relative_compute_error"] is not None]
    return {
        "checkpoints": len(predictions),
        "trajectories": len({row["trajectory"] for row in predictions}),
        "log10_mae": float(np.mean(abs(errors))),
        "mape_percent": float(100 * relative.mean()),
        "compute_mape_percent": float(100 * np.mean(compute_errors)) if compute_errors else None,
        "within_30_percent": float(100 * np.mean((predicted >= 0.7 * actual) & (predicted <= 1.3 * actual))),
        "spearman": float(spearmanr(actual, np.round(log_predicted, 12)).statistic) if has_ranks else None,
        "log10_r2": float(1 - np.dot(errors, errors) / log_variance) if varies else None,
        "geometric_error_factor": float(10 ** np.mean(abs(errors))),
        "median_predicted_over_reference": float(np.median(predicted / actual)),
    }


def summarize(predictions: list[dict], dimension: str) -> list[dict]:
    groups = defaultdict(list)
    for row in predictions:
        key = row["protocol"], row["method"], row["signals"]
        if dimension == "scope":
            groups[(*key, "all")].append(row)
            if row["protocol"].startswith("transfer"):
                scope = "in range" if row["within_train_range"] else "out of range"
                groups[(*key, scope)].append(row)
        else:
            groups[(*key, row[dimension])].append(row)
    return [dict(protocol=p, method=m, signals=s, **{dimension: d}) | metrics(group)
            for (p, m, s, d), group in groups.items()]


def learning_correlations(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        if row["role"] == "primary":
            groups[(row["family"], row["trajectory"])].append(row)
    correlations = []
    features = (*WEIGHTS, "wiki_bits_per_byte", "wiki_entropy_nats", "synthetic_bits_per_byte", "gutenberg_bits_per_byte")
    for (family, trajectory), group in groups.items():
        log_tokens = np.log10([int(row["train_tokens"]) for row in group])
        for name in features:
            values = [float(row[name]) for row in group]
            rho = spearmanr(log_tokens, values).statistic if len(set(log_tokens)) > 1 and len(set(values)) > 1 else None
            correlations.append(dict(family=family, trajectory=trajectory, signal=name,
                                     checkpoints=len(group), spearman=None if rho is None else float(rho)))
    return correlations


def write_report(output: Path, summary: list[dict], predictions: list[dict], rows: list[dict]) -> None:
    counts = defaultdict(int)
    for row in rows:
        counts[(row["family"], row["role"])] += 1
    with atomic_text(output / "report.md") as handle:
        handle.write("# ComputeTrace pilot results\n\n")
        handle.write("Training-token estimates use checkpoint weights and fixed evaluation texts. "
                     "The reference compute proxy is `6 × parameter count × training tokens`.\n\n")
        handle.write("| Family | Role | Checkpoints |\n|---|---|---:|\n")
        for (family, role), count in sorted(counts.items()):
            handle.write(f"| {family} | {role} | {count} |\n")
        handle.write("\n## Held-out predictions\n\n")
        handle.write("Factor is `10^MAE(log10 tokens)`. Lower is better for MAE, factor and MAPE. "
                     "The ±30% column gives the percentage of predictions within 30% of reference tokens. "
                     "Scores summarize checkpoints with correlated errors within trajectories.\n\n")
        handle.write("| Evaluation | Support | Estimator | Signals | n | log MAE | Factor | Token MAPE | Within ±30% |\n"
                     "|---|---|---|---|---:|---:|---:|---:|---:|\n")
        for row in summary:
            if row["protocol"] == "personal" or row["method"] not in {"median", "ridge"}:
                continue
            if row["scope"] != "all" and row["signals"] not in {"none", "loss", "loss+weights"}:
                continue
            handle.write(f"| {PROTOCOLS[row['protocol']]} | {row['scope']} | {row['method']} | {row['signals']} | "
                         f"{row['checkpoints']} | {row['log10_mae']:.3f} | {row['geometric_error_factor']:.2f}× | "
                         f"{row['mape_percent']:.1f}% | {row['within_30_percent']:.1f}% |\n")
        personal = [row for row in predictions if row["protocol"] == "personal"
                    and row["method"] == "ridge" and row["signals"] in {"loss", "loss+weights"}]
        if personal:
            handle.write("\n## SLM-Tavenel exploratory cases\n\n")
            handle.write("These cases were held out. The grown 25M checkpoint includes token positions from "
                         "the parent 10M stage and the growth continuation. Its compute fields are blank.\n\n")
            handle.write("| Checkpoint | Signals | Reference tokens | Estimated tokens | In train range |\n"
                         "|---|---|---:|---:|---|\n")
            for row in personal:
                handle.write(f"| {row['trajectory']} | {row['signals']} | {row['tokens']:,} | "
                             f"{row['predicted_tokens']:,.0f} | {row['within_train_range']} |\n")
        handle.write("\nSee `summary.csv` for all estimators and metrics, `trajectory_metrics.csv` for per-size "
                     "results, and `learning_correlations.csv` for within-trajectory trends.\n")


def analyze_study(rows: list[dict], output: Path, layers: list[dict]) -> None:
    from .plots import write_plots

    identities = [(row["family"], row["trajectory"], row["step"]) for row in rows]
    if len(set(identities)) != len(identities):
        raise ValueError("Features contain duplicate family/trajectory/step combinations")
    predictions = [prediction for fold in make_folds(rows) for prediction in predictions_for(fold)]
    if not predictions:
        raise ValueError("No valid splits. Extract at least two sizes from Pythia or DataDecide.")
    summary = summarize(predictions, "scope")
    write_csv(output / "predictions.csv", predictions)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "trajectory_metrics.csv", summarize(predictions, "trajectory"))
    write_csv(output / "learning_correlations.csv", learning_correlations(rows))
    write_report(output, summary, predictions, rows)
    write_plots(output, rows, predictions, summary, layers)
