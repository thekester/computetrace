"""Represent token estimates without discarding their log-space residuals."""

import math

import numpy as np


def finite_number(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def from_log10(value: float) -> float | None:
    try:
        result = 10.0 ** float(value)
    except OverflowError:
        return None
    return result if result > 0 and math.isfinite(result) else None


def log_predictions(rows: list[dict]) -> np.ndarray:
    return np.array([row["predicted_log10_tokens"] if "predicted_log10_tokens" in row
                     else math.log10(row["predicted_tokens"]) for row in rows])


def residual(row: dict) -> float:
    if "log10_residual" in row:
        return row["log10_residual"]
    return math.log10(row["predicted_tokens"]) - math.log10(row["tokens"])


def finite_mean(values, multiplier=1.0) -> float | None:
    if not values or any(value is None for value in values):
        return None
    try:
        return finite_number(math.fsum(value / len(values) for value in values) * multiplier)
    except OverflowError:
        return None
