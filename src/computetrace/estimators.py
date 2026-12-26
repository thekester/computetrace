"""Regressors and calibration-only preprocessing for the token study."""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import BayesianRidge, HuberRegressor, LinearRegression, Ridge, TheilSenRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, RobustScaler, StandardScaler

ROBUST_METHODS = ("ridge_robust", "huber", "theil_sen", "bayesian_ridge", "ridge_asinh", "ridge_clipped")
OBSERVABLES = frozenset({
    "log10_parameters", "wiki_bits_per_byte", "validation_nll",
    "weight_rms", "weight_layer_rms_cv", "weight_last_first_rms", "weight_near_zero",
    "weight_skew", "weight_kurtosis", "weight_exact_near_zero", "weight_exact_skew", "weight_exact_kurtosis",
    "weight_rms_times_sqrt_fan_in", "weight_rms_attention", "weight_rms_mlp",
    "weight_rms_attention_qkv", "weight_rms_attention_output", "weight_rms_mlp_expansion",
    "weight_rms_mlp_contraction", "weight_layer_q05", "weight_layer_q50", "weight_layer_q95",
    "weight_approx_stable_rank",
})


def feature_matrix(rows: list[dict], names: tuple[str, ...]) -> np.ndarray:
    forbidden = set(names) - OBSERVABLES
    if forbidden:
        raise ValueError(f"Unapproved observable columns: {sorted(forbidden)}")
    values = np.array([[float(row[name]) for name in names] for row in rows])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite observable in estimator inputs")
    return values


def make_estimator(method: str):
    if method == "ridge_robust":
        return make_pipeline(RobustScaler(), Ridge(alpha=1.0))
    if method == "ridge_asinh":
        return make_pipeline(StandardScaler(), FunctionTransformer(np.arcsinh), StandardScaler(), Ridge(alpha=1.0))
    if method == "ridge_clipped":
        return make_pipeline(MinMaxScaler(clip=True), StandardScaler(), Ridge(alpha=1.0))
    if method == "random_forest":
        return RandomForestRegressor(n_estimators=256, min_samples_leaf=2, random_state=433)
    regressors = {
        "ridge": Ridge(alpha=1.0),
        "linear": LinearRegression(),
        "huber": HuberRegressor(max_iter=2000),
        "theil_sen": TheilSenRegressor(random_state=433, max_subpopulation=1000),
        "bayesian_ridge": BayesianRidge(),
    }
    return make_pipeline(StandardScaler(), regressors[method])
