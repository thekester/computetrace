"""Per-fold support, exact Ridge decompositions and selective prediction."""

from collections import defaultdict

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler

from .estimators import feature_matrix
from .numerics import from_log10, residual
from .study import write_csv

DISTANCES = ("max_abs_z", "nearest_neighbor", "mahalanobis")
QUANTILES = (0.80, 0.90, 0.95, 1.0)
DISTANCE_SIGNALS = "loss+weights"


def checkpoint_fields(row: dict) -> dict:
    return {name: row[name] for name in ("family", "trajectory", "ref", "step")}


class RidgeDiagnostics:
    def __init__(self):
        self.distributions = []
        self.calibration = []
        self.contributions = []
        self.outliers = []

    def record(self, fold, signals, names, model, train, test, log_predictions):
        scaler, estimator = model.steps[0][1], model.steps[1][1]
        z_scores = scaler.transform(test)
        contributions = z_scores * estimator.coef_
        intercept = float(estimator.intercept_)
        train_min, train_max = train.min(axis=0), train.max(axis=0)
        outside = np.maximum(0, np.maximum(train_min - test, test - train_max)) / scaler.scale_
        fold_fields = {"protocol": fold.protocol, "fold": fold.name, "signals": signals}
        calibration_z = scaler.transform(train)
        for j, name in enumerate(names):
            self.distributions.append(fold_fields | {
                "feature": name, "calibration_count": len(train), "test_count": len(test),
                "calibration_mean": scaler.mean_[j], "calibration_std": np.sqrt(scaler.var_[j]),
                "standardization_scale": scaler.scale_[j], "calibration_min": train_min[j],
                "calibration_max": train_max[j], "calibration_min_z": calibration_z[:, j].min(),
                "calibration_max_z": calibration_z[:, j].max(), "calibration_constant": scaler.var_[j] == 0,
                "test_min": test[:, j].min(), "test_max": test[:, j].max(),
                "test_min_z": z_scores[:, j].min(), "test_max_z": z_scores[:, j].max(),
                "test_outside_calibration_range": int(np.count_nonzero(outside[:, j])),
                "ridge_coefficient": estimator.coef_[j], "ridge_intercept": intercept,
            })
            for i, row in enumerate(fold.train):
                z = calibration_z[i, j]
                self.calibration.append(fold_fields | checkpoint_fields(row) | {
                    "feature": name, "value": train[i, j], "z_score": z,
                    "coefficient": estimator.coef_[j], "log10_contribution": z * estimator.coef_[j],
                    "ridge_intercept": intercept,
                })
        reconstructed = intercept + contributions.sum(axis=1)
        np.testing.assert_allclose(reconstructed, log_predictions, rtol=1e-12, atol=1e-12)
        for i, row in enumerate(fold.test):
            observed = int(row["train_tokens"])
            log_error = log_predictions[i] - np.log10(observed)
            fields = fold_fields | checkpoint_fields(row) | {
                "reference_tokens": observed, "predicted_tokens": from_log10(log_predictions[i]),
                "predicted_log10_tokens": log_predictions[i], "predicted_over_reference": from_log10(log_error),
                "ridge_intercept": intercept, "log10_error": log_error,
                "max_abs_z": np.abs(z_scores[i]).max(), "max_outside_calibration_range_scaled": outside[i].max(),
            }
            for j, name in enumerate(names):
                self.contributions.append(fields | {
                    "feature": name, "value": test[i, j], "z_score": z_scores[i, j],
                    "coefficient": estimator.coef_[j], "log10_contribution": contributions[i, j],
                    "outside_calibration_range_scaled": outside[i, j],
                })
            if abs(log_error) >= 1:
                top = int(np.argmax(np.abs(contributions[i])))
                self.outliers.append(fields | {
                    "absolute_log10_error": abs(log_error), "largest_contribution_feature": names[top],
                    "largest_log10_contribution": contributions[i, top], "largest_contribution_z": z_scores[i, top],
                })

    def write(self, output):
        write_csv(output / "feature_distribution_shift.csv", self.distributions)
        write_csv(output / "calibration_z_scores.csv", self.calibration)
        write_csv(output / "ridge_contributions.csv", self.contributions)
        write_csv(output / "outlier_checkpoints.csv", sorted(
            self.outliers, key=lambda row: row["absolute_log10_error"], reverse=True
        ), fieldnames=list(self.contributions[0].keys())[:-5] + [
            "absolute_log10_error", "largest_contribution_feature", "largest_log10_contribution", "largest_contribution_z",
        ])


def support_distances(calibration: np.ndarray, points: np.ndarray) -> dict[str, np.ndarray]:
    scaler = StandardScaler().fit(calibration)
    train, test = scaler.transform(calibration), scaler.transform(points)
    # A small isotropic variance floor keeps constant and rank-deficient folds well-defined.
    covariance = LedoitWolf().fit(train).covariance_ + 1e-6 * np.eye(train.shape[1])
    whitened = np.linalg.solve(np.linalg.cholesky(covariance), test.T).T
    mahalanobis = np.hypot.reduce(whitened, axis=1)
    nearest = np.array([np.hypot.reduce(train - point, axis=1).min() for point in test])
    return {"max_abs_z": np.abs(test).max(axis=1), "nearest_neighbor": nearest,
            "mahalanobis": mahalanobis}


def abstention_for_fold(fold, names, predictions, quantile, selected_policy="none"):
    train = feature_matrix(fold.train, names)
    test = feature_matrix(fold.test, names)
    identities = [(row.get("family"), row["trajectory"]) for row in fold.train]
    encoded = {key: i for i, key in enumerate(dict.fromkeys(identities))}
    groups = np.array([encoded[key] for key in identities])
    scores = support_distances(train, test) if len(train) >= 2 else {}
    cross_fitted = defaultdict(list)
    for group in np.unique(groups):
        held_out = groups == group
        if (~held_out).sum() >= 2:
            for name, values in support_distances(train[~held_out], train[held_out]).items():
                cross_fitted[name].extend(values)
    for i, prediction in enumerate(predictions):
        yield dict(prediction, policy="none", quantile=None, selected=selected_policy == "none", accepted=True,
                   calibration_score_count=None, threshold=None, distance=None,
                   reported_tokens=prediction["predicted_tokens"])
        for name in DISTANCES:
            if not cross_fitted[name]:
                continue
            for q in sorted({*QUANTILES, quantile}):
                threshold = float(np.quantile(cross_fitted[name], q, method="higher"))
                distance = float(scores[name][i])
                accepted = distance <= threshold
                yield dict(prediction, policy=name, quantile=q, selected=q == quantile and name == selected_policy,
                           accepted=accepted, calibration_score_count=len(cross_fitted[name]),
                           threshold=threshold, distance=distance,
                           reported_tokens=prediction["predicted_tokens"] if accepted else None)


def summarize_abstention(rows, metrics, trajectory_macro_metrics):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["protocol"], row["policy"], row["quantile"])].append(row)
    results = []
    for (protocol, policy, quantile), group in groups.items():
        kept = [row for row in group if row["accepted"]]
        large = [row for row in group if abs(residual(row)) >= 1]
        kept_large = sum(row["accepted"] for row in large)
        trajectories = defaultdict(list)
        for row in group:
            trajectories[(row["family"], row["trajectory"])].append(row["accepted"])
        results.append({
            "protocol": protocol, "policy": policy, "quantile": quantile, "eligible": len(group),
            "accepted": len(kept), "coverage_percent": 100 * len(kept) / len(group),
            "eligible_trajectories": len(trajectories),
            "macro_coverage_percent": 100 * float(np.mean([np.mean(flags) for flags in trajectories.values()])),
            "large_errors_total": len(large), "large_errors_avoided": len(large) - kept_large,
            "large_errors_avoided_percent": 100 * (len(large) - kept_large) / len(large) if large else None,
        } | (metrics(kept) | trajectory_macro_metrics(kept) if kept else {}))
    return results
