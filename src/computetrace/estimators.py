"""Regressors and calibration-only preprocessing for the token study."""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import BayesianRidge, HuberRegressor, LinearRegression, Ridge, TheilSenRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, RobustScaler, StandardScaler

ROBUST_METHODS = ("ridge_robust", "huber", "theil_sen", "bayesian_ridge", "ridge_asinh", "ridge_clipped")


def feature_matrix(rows: list[dict], names: tuple[str, ...]) -> np.ndarray:
    return np.array([[float(row[name]) for name in names] for row in rows])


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
