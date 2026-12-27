"""Loss-only inverse learning curves, fitted on calibration observations."""
import math

import numpy as np
from scipy.optimize import minimize_scalar


def fit_power(tokens, loss, constrained=False):
    """Profile least squares over alpha. Scale D by its minimum for stability."""
    tokens, loss = np.asarray(tokens, float), np.asarray(loss, float)
    if (tokens.shape != loss.shape or tokens.ndim != 1 or not np.isfinite(tokens).all()
            or not np.isfinite(loss).all() or np.any(tokens <= 0) or np.any(loss <= 0)):
        raise ValueError("Expected finite positive calibration tokens and losses")
    if len(np.unique(tokens)) < 3 or np.ptp(loss) == 0:
        return {"fit_status": "unidentifiable"}
    scale = float(tokens.min())
    x = np.log(tokens / scale)
    centered = loss - loss.mean()

    def solve(alpha):
        z = np.exp(-alpha * x)
        dz = z - z.mean()
        amplitude = max(0., float(dz @ centered / (dz @ dz)))
        floor = float(loss.mean() - amplitude * z.mean())
        if constrained:
            floor = float(np.clip(floor, 0, loss.min()))
            amplitude = max(0., float(z @ (loss - floor) / (z @ z)))
        residuals = loss - floor - amplitude * z
        return float(residuals @ residuals), floor, amplitude

    # Compare both boundaries explicitly. A nearly logarithmic limit can
    # otherwise return a spurious huge negative floor at tiny positive alpha.
    low, high = 1e-5, 10.
    try:
        optimum = minimize_scalar(lambda a: solve(a)[0], bounds=(low, high),
                                  method="bounded", options={"xatol": 1e-10})
    except (FloatingPointError, ValueError, RuntimeError):
        return {"fit_status": "fit_failed"}
    if not optimum.success or not math.isfinite(optimum.fun):
        return {"fit_status": "fit_failed"}
    alpha = float(min((low, high, optimum.x), key=lambda a: solve(a)[0]))
    sse, floor, amplitude = solve(alpha)
    z = np.exp(-alpha * x)
    jacobian = np.column_stack((np.ones_like(x), z, -amplitude * x * z))
    condition = np.linalg.cond(jacobian)
    fit = {"floor": floor, "amplitude": amplitude, "scale_tokens": scale, "alpha": alpha,
           "sse": sse, "condition": float(condition) if np.isfinite(condition) else None,
           "floor_bound": constrained and floor in (0., loss.min())}
    if (amplitude <= 0 or alpha <= low * 1.01 or alpha >= high - 1e-5
            or not math.isfinite(condition) or condition > 1e8):
        return fit | {"fit_status": "unidentifiable"}
    return fit | {"fit_status": "ok"}


def invert_power(fit, loss):
    if fit["fit_status"] != "ok":
        return None, fit["fit_status"]
    gap = loss - fit["floor"]
    if gap <= 0:
        return None, "impossible_inversion"
    prediction = (math.log10(fit["scale_tokens"]) +
                  (math.log10(fit["amplitude"]) - math.log10(gap)) / fit["alpha"])
    if not math.isfinite(prediction):
        return None, "nonfinite"
    return prediction, "ok"
