"""Trajectory-held-out and cross-family estimates of cumulative training tokens."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from .diagnostics import DISTANCE_SIGNALS, RidgeDiagnostics, abstention_for_fold, summarize_abstention
from .estimators import ROBUST_METHODS, feature_matrix, make_estimator
from .numerics import finite_mean, finite_number, from_log10, log_predictions
from .study import atomic_text, write_csv

SIZE = ("log10_parameters",)
LOSS = ("wiki_bits_per_byte",)
WEIGHTS = (
    "weight_rms", "weight_layer_rms_cv", "weight_last_first_rms", "weight_near_zero",
    "weight_skew", "weight_kurtosis",
)
EXACT_WEIGHTS = WEIGHTS[:3] + ("weight_exact_near_zero", "weight_exact_skew", "weight_exact_kurtosis")
SIGNALS = {
    "size": SIZE,
    "loss": LOSS,
    "weights": WEIGHTS,
    "loss+weights": LOSS + WEIGHTS,
    "size+loss": SIZE + LOSS,
    "size+weights": SIZE + WEIGHTS,
    "size+loss+weights": SIZE + LOSS + WEIGHTS,
}
BASE_SIGNALS = tuple(SIGNALS)
ABLATIONS = {}
FEATURE_NAMES = {SIZE[0]: "size", LOSS[0]: "loss"} | {name: name.removeprefix("weight_") for name in WEIGHTS}
for parent in BASE_SIGNALS:
    for column in SIGNALS[parent]:
        name = f"{parent}:without_{FEATURE_NAMES[column]}"
        ABLATIONS[name] = parent, (column,)
        SIGNALS[name] = tuple(other for other in SIGNALS[parent] if other != column)
for parent in ("loss+weights", "size+loss+weights"):
    removed = ("weight_rms", "weight_kurtosis")
    name = f"{parent}:without_rms+kurtosis"
    ABLATIONS[name] = parent, removed
    SIGNALS[name] = tuple(column for column in SIGNALS[parent] if column not in removed)

PROTOCOLS = {
    "pythia_size_holdout": "Pythia size holdout",
    "datadecide_size_holdout": "DataDecide size holdout",
    "transfer_full": "Pythia → DataDecide, primary checkpoints",
    "transfer_early": "Pythia → DataDecide, early calibration",
    "personal": "Pythia → SLM-Tavenel, exploratory",
    "standard_seed_holdout": "Standard Pythia seed holdout within size",
    "standard_size_holdout": "Standard Pythia size holdout across seeds",
    "paired_corpus_transfer": "Matched standard and deduplicated Pythia corpus transfer",
}


@dataclass(frozen=True)
class Fold:
    protocol: str
    name: str
    train: list[dict]
    test: list[dict]

    def __post_init__(self):
        train = {trajectory_id(row) for row in self.train}
        test = {trajectory_id(row) for row in self.test}
        if not train or not test:
            raise ValueError(f"Expected nonempty calibration and test sets for {self.name}")
        if train & test:
            raise ValueError(f"A training trajectory crosses calibration and test in {self.name}")
        if self.protocol in {"size_holdout", "standard_size_holdout", "pythia_size_holdout",
                             "datadecide_size_holdout", "standard_seed_holdout", "seed_holdout"}:
            if any("parameters" in row for row in self.train + self.test):
                counts = [{int(row["parameters"]) for row in split} for split in (self.train, self.test)]
                if self.protocol.endswith("seed_holdout"):
                    if len(counts[0] | counts[1]) != 1:
                        raise ValueError("Same-size evaluation requires matching parameter counts")
                elif len(counts[1]) != 1 or counts[0] & counts[1]:
                    raise ValueError("Size holdout requires one unseen parameter count")
        # Each public repository in these manifests represents one training history.
        for field in ("repo", "weights_hash", "checkpoint_id", "history_id"):
            seen = {row[field] for row in self.train if row.get(field)}
            if any(row.get(field) in seen for row in self.test):
                raise ValueError(f"An aliased {field} crosses calibration and test in {self.name}")


def trajectory_id(row):
    return row.get("family"), row["trajectory"]


@dataclass(frozen=True)
class GridFold:
    fold: Fold
    comparison: str
    control_removed_tokens: int | None = None
    require_disjoint_steps: bool = False


GRID_PROTOCOLS = (
    "seed_holdout", "seed_step_holdout", "matched_step_control", "interpolation_holdout",
    "extrapolation_holdout", "irregular_grid_holdout", "size_holdout", "corpus_holdout", "architecture_holdout",
    "paired_shared_grid", "paired_irregular_grid",
)


def uses_shared_step_scale(rows):
    """Detect when optimizer steps encode the same exposure in every trajectory."""
    tokens_per_step = set()
    for row in rows:
        steps, tokens = int(row["step"]), int(row["train_tokens"])
        if steps <= 0 or tokens <= 0 or tokens % steps:
            return False
        tokens_per_step.add(tokens // steps)
    return len(tokens_per_step) == 1


def duration_folds(base: Fold, comparison: str):
    yield GridFold(Fold("seed_holdout", base.name, base.train, base.test), comparison)
    shared = uses_shared_step_scale(base.train + base.test)
    positions = defaultdict(list)
    for row in base.train:
        positions[int(row["train_tokens"])].append(row)
    for target in base.test:
        held = int(target["train_tokens"])
        step = int(target["step"])
        name = f"{base.name}@{target['ref']}"
        train = [row for row in base.train if int(row["train_tokens"]) != held
                 and (not shared or int(row["step"]) != step)]
        if len(train) < 2:
            continue
        yield GridFold(Fold("seed_step_holdout", name, train, [target]), comparison, require_disjoint_steps=shared)
        budgets = [int(row["train_tokens"]) for row in train]
        bracketed = min(budgets) < held < max(budgets)
        split = "interpolation_holdout" if bracketed else "extrapolation_holdout"
        yield GridFold(Fold(split, name, train, [target]), comparison, require_disjoint_steps=shared)

        removed = Counter(trajectory_id(row) for row in positions[held]) if held in positions else None
        if not removed:
            continue
        for alternative, members in sorted(positions.items()):
            if alternative == held or Counter(trajectory_id(row) for row in members) != removed:
                continue
            control = [row for row in base.train if int(row["train_tokens"]) != alternative]
            control_name = f"{name}:without_{alternative}_tokens"
            yield GridFold(Fold("matched_step_control", control_name, control, [target]), comparison, alternative)


def make_grid_folds(rows: list[dict]):
    for fold in make_folds(rows):
        if fold.protocol == "standard_seed_holdout":
            yield from duration_folds(fold, "standard_pythia_same_size")
        if fold.protocol in {"pythia_size_holdout", "datadecide_size_holdout", "standard_size_holdout"}:
            yield GridFold(Fold("size_holdout", fold.name, fold.train, fold.test), fold.protocol)
        if fold.protocol == "paired_corpus_transfer":
            yield GridFold(Fold("corpus_holdout", fold.name, fold.train, fold.test), "matched_pythia_size_and_seed")
        if fold.protocol == "transfer_full":
            yield GridFold(Fold("architecture_holdout", "gpt-neox_to_olmo", fold.train, fold.test), "gpt-neox_to_olmo")
            yield GridFold(Fold("architecture_holdout", "olmo_to_gpt-neox", fold.test, fold.train), "olmo_to_gpt-neox")

    controlled = defaultdict(list)
    for row in rows:
        if row["family"] == "controlled" and row["role"] == "primary":
            controlled[row["size"]].append(row)
    for size, members in sorted(controlled.items()):
        trajectories = sorted({row["trajectory"] for row in members})
        # A disjoint irregular grid presents unseen durations even before any calibration exclusions.
        irregular = len({int(row["train_tokens"]) for row in members}) == len(members)
        if len(trajectories) >= 2:
            for name in trajectories:
                train = [row for row in members if row["trajectory"] != name]
                test = [row for row in members if row["trajectory"] == name]
                yield from duration_folds(Fold("seed_holdout", name, train, test), "controlled_same_size")
                if irregular:
                    yield GridFold(Fold("irregular_grid_holdout", name, train, test), "controlled_same_size",
                                   require_disjoint_steps=uses_shared_step_scale(train + test))
        if len(controlled) >= 2:
            train = [row for other, group in controlled.items() if other != size for row in group]
            yield GridFold(Fold("size_holdout", size, train, members), "controlled_size")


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

    standard = [row for row in rows if row["family"] == "pythia-standard" and row["role"] == "primary"]
    sizes = defaultdict(list)
    for row in standard:
        sizes[row["trajectory"].rsplit("-seed", 1)[0]].append(row)
    for size, members in sorted(sizes.items()):
        seeds = sorted({row["trajectory"] for row in members})
        if len(seeds) >= 2:
            for held_out in seeds:
                train = [row for row in members if row["trajectory"] != held_out]
                test = [row for row in members if row["trajectory"] == held_out]
                yield Fold("standard_seed_holdout", held_out, train, test)
        if len(sizes) >= 2:
            train = [row for other, group in sizes.items() if other != size for row in group]
            yield Fold("standard_size_holdout", size, train, members)

    standard_pairs = defaultdict(list)
    deduplicated_pairs = defaultdict(list)
    for row in rows:
        if row["family"] == "pythia-standard-paired" and row["role"] == "primary":
            standard_pairs[row["trajectory"]].append(row)
    for row in pythia:
        deduplicated_pairs[row["trajectory"]].append(row)
    for size in sorted(standard_pairs.keys() & deduplicated_pairs.keys()):
        standard_run, deduplicated_run = standard_pairs[size], deduplicated_pairs[size]
        if {int(row["step"]) for row in standard_run} != {int(row["step"]) for row in deduplicated_run}:
            raise ValueError(f"Paired corpus comparison requires matching steps for {size}")
        if len({int(row["parameters"]) for row in standard_run + deduplicated_run}) != 1:
            raise ValueError(f"Paired corpus comparison requires matching parameter counts for {size}")
        if ({(int(row["step"]), int(row["train_tokens"])) for row in standard_run}
                != {(int(row["step"]), int(row["train_tokens"])) for row in deduplicated_run}):
            raise ValueError(f"Paired corpus comparison requires matching token positions for {size}")
        yield Fold("paired_corpus_transfer", f"{size}:standard_to_deduped", standard_run, deduplicated_run)
        yield Fold("paired_corpus_transfer", f"{size}:deduped_to_standard", deduplicated_run, standard_run)


def estimate(fold: Fold, method: str, feature_set: str) -> np.ndarray:
    logs, _ = fit_predict(fold, method, feature_set)
    return np.array([from_log10(log) for log in logs], dtype=float)


def fit_predict(fold: Fold, method: str, feature_set: str, diagnostics=None, feature_panels=None):
    tokens = [int(row["train_tokens"]) for row in fold.train]
    if min(tokens) <= 0:
        raise ValueError(f"Nonpositive calibration token count in {fold.name}")
    log_tokens = np.log10(tokens)
    if method == "median":
        return np.full(len(fold.test), np.median(log_tokens)), None
    names = (SIGNALS if feature_panels is None else feature_panels)[feature_set]
    if not names:
        return np.full(len(fold.test), log_tokens.mean()), None
    train, test = feature_matrix(fold.train, names), feature_matrix(fold.test, names)
    model = make_estimator(method).fit(train, log_tokens)
    if method == "bayesian_ridge":
        log_predictions, uncertainty = model.predict(test, return_std=True)
    else:
        log_predictions, uncertainty = model.predict(test), None
    if not np.isfinite(log_predictions).all():
        raise ValueError(f"Nonfinite log-token prediction for {fold.name}/{method}/{feature_set}")
    if diagnostics is not None and method == "ridge":
        diagnostics.record(fold, feature_set, names, model, train, test, log_predictions)
    return log_predictions, uncertainty


def predictions_for(fold: Fold, diagnostics=None, variants=None, feature_panels=None):
    train_tokens = [int(row["train_tokens"]) for row in fold.train]
    lower, upper = min(train_tokens), max(train_tokens)
    if variants is None:
        variants = [("median", "none"), *(("ridge", name) for name in SIGNALS)]
        variants.extend((method, name) for method in ("linear", "random_forest", *ROBUST_METHODS)
                        for name in ("loss", "loss+weights"))
    for method, name in variants:
        logs, uncertainty = fit_predict(fold, method, name, diagnostics, feature_panels)
        for i, row in enumerate(fold.test):
            log_prediction = float(logs[i])
            value = from_log10(log_prediction)
            observed = int(row["train_tokens"])
            if observed <= 0:
                raise ValueError(f"Nonpositive test token count in {fold.name}")
            log_observed = float(np.log10(observed))
            log_residual = log_prediction - log_observed
            ratio = from_log10(log_residual)
            relative_error = abs(ratio - 1) if ratio is not None else (1.0 if log_residual < 0 else None)
            flops = float(row["reference_flops"]) if row["reference_flops"] else None
            inferred_flops = from_log10(log_prediction + np.log10(6 * int(row["parameters"]))) if flops is not None else None
            yield {
                "protocol": fold.protocol, "fold": fold.name, "method": method, "signals": name,
                "family": row["family"], "trajectory": row["trajectory"], "ref": row["ref"],
                "role": row["role"], "tokens": observed, "predicted_tokens": value,
                "reference_log10_tokens": log_observed, "predicted_log10_tokens": log_prediction,
                "log10_residual": log_residual, "absolute_log10_residual": abs(log_residual),
                "predicted_over_reference": ratio, "absolute_relative_token_error": relative_error,
                "train_min_tokens": lower, "train_max_tokens": upper, "within_train_range": lower <= observed <= upper,
                "reference_flops": flops, "predicted_flops": inferred_flops,
                "absolute_relative_compute_error": relative_error if flops is not None else None,
                "bayesian_log10_predictive_std": None if uncertainty is None else uncertainty[i],
                "bayesian_interval95_low_tokens": None if uncertainty is None else from_log10(log_prediction - 1.96 * uncertainty[i]),
                "bayesian_interval95_high_tokens": None if uncertainty is None else from_log10(log_prediction + 1.96 * uncertainty[i]),
            }


def metrics(predictions: list[dict]) -> dict:
    actual = np.array([row["tokens"] for row in predictions], dtype=float)
    log_actual, log_predicted = np.log10(actual), log_predictions(predictions)
    errors = log_predicted - log_actual
    ratios = [from_log10(error) for error in errors]
    relative = [abs(ratio - 1) if ratio is not None else (1.0 if error < 0 else None)
                for ratio, error in zip(ratios, errors, strict=True)]
    log_mae = finite_mean(list(abs(errors)))
    low, high = np.log10(0.7), np.log10(1.3)
    within = ((errors >= low) | np.isclose(errors, low, rtol=0, atol=1e-14)) & (
        (errors <= high) | np.isclose(errors, high, rtol=0, atol=1e-14))
    log_variance = np.sum((log_actual - log_actual.mean()) ** 2)
    varies = len(set(actual)) > 1
    ranks = [round(float(value), 12) for value in log_predicted]
    has_ranks = varies and len(set(ranks)) > 1
    compute_errors = [row["absolute_relative_compute_error"] for row in predictions
                      if row.get("reference_flops") is not None or row.get("absolute_relative_compute_error") is not None]
    interval_hits = [row["bayesian_interval95_low_tokens"] <= row["tokens"] <= row["bayesian_interval95_high_tokens"]
                     for row in predictions if row.get("bayesian_interval95_low_tokens") is not None
                     and row.get("bayesian_interval95_high_tokens") is not None]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        r2 = finite_number(1 - np.dot(errors, errors) / log_variance) if varies else None
    return {
        "checkpoints": len(predictions),
        "trajectories": len({trajectory_id(row) for row in predictions}),
        "log10_mae": log_mae,
        "mape_percent": finite_mean(relative, 100),
        "compute_mape_percent": finite_mean(compute_errors, 100),
        "within_30_percent": float(100 * np.mean(within)),
        "spearman": float(spearmanr(actual, ranks).statistic) if has_ranks else None,
        "log10_r2": r2,
        "geometric_error_factor": from_log10(log_mae) if log_mae is not None else None,
        "median_predicted_over_reference": float(np.quantile(ratios, 0.5)) if None not in ratios else None,
        "unrepresentable_predictions": sum(row["predicted_tokens"] is None for row in predictions),
        "unrepresentable_ratios": ratios.count(None),
        "bayesian_interval95_empirical_coverage_percent": 100 * float(np.mean(interval_hits)) if interval_hits else None,
    }


def trajectory_macro_metrics(predictions: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in predictions:
        groups[trajectory_id(row)].append(row)
    scores = [metrics(group) for group in groups.values()]
    log_mae = finite_mean([score["log10_mae"] for score in scores])
    return {
        "checkpoints": len(predictions), "trajectories": len(scores), "macro_log10_mae": log_mae,
        "macro_geometric_error_factor": from_log10(log_mae) if log_mae is not None else None,
        "macro_mape_percent": finite_mean([score["mape_percent"] for score in scores]),
        "macro_within_30_percent": finite_mean([score["within_30_percent"] for score in scores]),
    }


def summarize_ablations(predictions: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in predictions:
        if row["method"] == "ridge":
            groups[(row["protocol"], "pooled", row["signals"])].append(row)
            groups[(row["protocol"], row["fold"], row["signals"])].append(row)
    scores = {key: metrics(group) for key, group in groups.items()}
    result = []
    for (protocol, fold, signals), score in scores.items():
        baseline, removed = ABLATIONS.get(signals, (signals, ()))
        base_score = scores[(protocol, fold, baseline)]
        delta = score["log10_mae"] - base_score["log10_mae"]
        result.append({
            "protocol": protocol, "fold": fold, "signals": signals,
            "with_size": "log10_parameters" in SIGNALS[signals], "features": ",".join(SIGNALS[signals]),
            "removed": ",".join(removed), "removal_count": len(removed),
            "comparison": baseline, "delta_log10_mae": delta, "factor_over_comparison": from_log10(delta),
        } | score)
    return result


def summarize(predictions: list[dict], dimension: str, score=metrics) -> list[dict]:
    groups = defaultdict(list)
    for row in predictions:
        key = row["protocol"], row["method"], row["signals"]
        if dimension == "scope":
            groups[(*key, "all")].append(row)
            if row["protocol"].startswith("transfer"):
                scope = "in range" if row["within_train_range"] else "out of range"
                groups[(*key, scope)].append(row)
        else:
            groups[(*key, row["family"], row[dimension])].append(row)
    result = []
    for (protocol, method, signals, *labels), group in groups.items():
        group_key = {"protocol": protocol, "method": method, "signals": signals, dimension: labels[-1]}
        if dimension != "scope":
            group_key["family"] = labels[0]
        result.append(group_key | score(group))
    return result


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
        handle.write("# ComputeTrace v0.2 analysis\n\n")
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
            if row["method"] == "ridge" and row["signals"] not in BASE_SIGNALS:
                continue
            if row["scope"] != "all" and row["signals"] not in {"none", "loss", "loss+weights"}:
                continue
            factor = f"{row['geometric_error_factor']:.2f}×" if row["geometric_error_factor"] is not None else "—"
            mape = f"{row['mape_percent']:.1f}%" if row["mape_percent"] is not None else "—"
            handle.write(f"| {PROTOCOLS[row['protocol']]} | {row['scope']} | {row['method']} | {row['signals']} | "
                         f"{row['checkpoints']} | {row['log10_mae']:.3f} | {factor} | "
                         f"{mape} | {row['within_30_percent']:.1f}% |\n")
        personal = [row for row in predictions if row["protocol"] == "personal"
                    and row["method"] == "ridge" and row["signals"] in {"loss", "loss+weights"}]
        if personal:
            handle.write("\n## SLM-Tavenel exploratory cases\n\n")
            handle.write("These cases were held out. The grown 25M checkpoint includes token positions from "
                         "the parent 10M stage and the growth continuation. Its compute fields are blank.\n\n")
            handle.write("| Checkpoint | Signals | Reference tokens | Estimated tokens | In train range |\n"
                         "|---|---|---:|---:|---|\n")
            for row in personal:
                prediction = f"{row['predicted_tokens']:,.0f}" if row["predicted_tokens"] is not None else "—"
                handle.write(f"| {row['trajectory']} | {row['signals']} | {row['tokens']:,} | "
                             f"{prediction} | {row['within_train_range']} |\n")
        handle.write("\n`summary.csv` weights checkpoints equally. `trajectory_metrics.csv` reports each trajectory "
                     "separately. `trajectory_summary.csv` gives each trajectory equal weight. "
                     "Out-of-range token representations are blank and finite log residuals remain in `predictions.csv`.\n")


def analyze_study(rows: list[dict], output: Path, layers: list[dict], abstention_quantile: float = 0.95,
                  protocols: list[str] | None = None, abstention_policy: str = "none") -> None:
    from .plots import write_plots
    from .publication import write_publication_figures

    identities = [(row["family"], row["trajectory"], row["step"]) for row in rows]
    if len(set(identities)) != len(identities):
        raise ValueError("Features contain duplicate family/trajectory/step combinations")
    folds = list(make_folds(rows))
    missing = set(protocols or ()) - {fold.protocol for fold in folds}
    if missing:
        raise ValueError(f"Requested protocols have no available folds: {', '.join(sorted(missing))}")
    diagnostics = RidgeDiagnostics()
    predictions = []
    abstentions = []
    used = set()
    for fold in folds:
        if protocols and fold.protocol not in protocols:
            continue
        used.update((row["family"], row["trajectory"], row["step"]) for row in fold.train + fold.test)
        current = list(predictions_for(fold, diagnostics))
        baseline = [row for row in current if row["method"] == "ridge" and row["signals"] == DISTANCE_SIGNALS]
        abstentions.extend(abstention_for_fold(fold, SIGNALS[DISTANCE_SIGNALS], baseline, abstention_quantile,
                                               abstention_policy))
        predictions.extend(current)
    if not predictions:
        raise ValueError("No valid splits for the available checkpoints and selected protocols.")
    if protocols:
        rows = [row for row in rows if (row["family"], row["trajectory"], row["step"]) in used]
        layers = [row for row in layers if (row["family"], row["trajectory"], row["step"]) in used]
    summary = summarize(predictions, "scope")
    write_csv(output / "predictions.csv", predictions)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "trajectory_metrics.csv", summarize(predictions, "trajectory"))
    write_csv(output / "trajectory_summary.csv", summarize(predictions, "scope", trajectory_macro_metrics))
    write_csv(output / "learning_correlations.csv", learning_correlations(rows))
    diagnostics.write(output)
    ablations = summarize_ablations(predictions)
    write_csv(output / "feature_ablation.csv", ablations)
    write_csv(output / "robustness.csv", [row for row in summary if row["scope"] == "all"
                                         and row["signals"] in {"none", "loss", "loss+weights"}])
    write_csv(output / "abstention_predictions.csv", abstentions)
    coverage = summarize_abstention(abstentions, metrics, trajectory_macro_metrics)
    write_csv(output / "abstention.csv", coverage)
    write_report(output, summary, predictions, rows)
    write_plots(output, rows, predictions, summary, layers)
    write_publication_figures(output / "figures", ablations, diagnostics, coverage)
