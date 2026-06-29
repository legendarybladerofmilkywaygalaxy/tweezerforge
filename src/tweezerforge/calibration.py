from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

Array = np.ndarray
Objective = Callable[[dict[int, float]], float]


@dataclass(frozen=True)
class ZernikeScanResult:
    mode_index: int
    coefficients: Array
    scores: Array
    best_coefficient: float
    best_score: float
    fitted_optimum: float | None = None


def parabolic_optimum(coefficients: Array, scores: Array, maximize: bool = True) -> tuple[float, dict[str, float]]:
    """Fit a quadratic metric curve and return the fitted optimum.

    Parameters
    ----------
    coefficients:
        Zernike coefficients scanned experimentally or in simulation.
    scores:
        Scalar quality metric at each coefficient. Larger is better by default.
    maximize:
        If ``True``, choose the maximum of the fitted parabola; otherwise choose
        the minimum.
    """
    x = np.asarray(coefficients, dtype=float)
    y = np.asarray(scores, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("coefficients and scores must be one-dimensional arrays of equal length")
    if len(x) < 3:
        idx = int(np.argmax(y) if maximize else np.argmin(y))
        return float(x[idx]), {"a": float("nan"), "b": float("nan"), "c": float("nan"), "r_squared": float("nan")}

    a, b, c = np.polyfit(x, y, deg=2)
    if abs(a) < 1e-15:
        idx = int(np.argmax(y) if maximize else np.argmin(y))
        optimum = float(x[idx])
    else:
        optimum = float(-b / (2 * a))
        optimum = float(np.clip(optimum, x.min(), x.max()))
        # If curvature has the wrong sign, fall back to measured best.
        if maximize and a > 0:
            optimum = float(x[int(np.argmax(y))])
        if (not maximize) and a < 0:
            optimum = float(x[int(np.argmin(y))])

    y_hat = a * x**2 + b * x + c
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return optimum, {"a": float(a), "b": float(b), "c": float(c), "r_squared": r2}


def scan_zernike_mode(
    objective: Objective,
    mode_index: int,
    coefficients: Array,
    maximize: bool = True,
) -> ZernikeScanResult:
    """Evaluate one Zernike mode over a coefficient grid.

    ``objective`` receives a dictionary such as ``{5: 0.12}`` and returns a
    scalar quality score. In the lab, that function can write the phase mask,
    capture a camera image, fit traps, and return a uniformity/quality metric.
    """
    coeffs = np.asarray(coefficients, dtype=float)
    scores = np.asarray([objective({int(mode_index): float(c)}) for c in coeffs], dtype=float)
    best_idx = int(np.argmax(scores) if maximize else np.argmin(scores))
    fitted, _ = parabolic_optimum(coeffs, scores, maximize=maximize)
    return ZernikeScanResult(
        mode_index=int(mode_index),
        coefficients=coeffs,
        scores=scores,
        best_coefficient=float(coeffs[best_idx]),
        best_score=float(scores[best_idx]),
        fitted_optimum=fitted,
    )


def bayesian_optimize_zernike(
    objective: Objective,
    modes: list[int],
    bounds: dict[int, tuple[float, float]],
    n_initial: int = 8,
    n_iter: int = 24,
    candidates_per_iter: int = 512,
    seed: int | None = 0,
) -> tuple[dict[int, float], list[tuple[dict[int, float], float]]]:
    """Small Gaussian-process Bayesian optimization helper for Zernike tuning.

    The objective is intentionally user supplied because the expensive step may
    be a physical experiment. If scikit-learn is not installed, this function
    falls back to seeded random search while keeping the same return type.
    """
    rng = np.random.default_rng(seed)
    modes = [int(m) for m in modes]
    low = np.asarray([bounds[m][0] for m in modes], dtype=float)
    high = np.asarray([bounds[m][1] for m in modes], dtype=float)
    if np.any(high <= low):
        raise ValueError("each Zernike bound must satisfy high > low")

    def sample(n: int) -> Array:
        return rng.uniform(low, high, size=(n, len(modes)))

    def as_dict(row: Array) -> dict[int, float]:
        return {m: float(v) for m, v in zip(modes, row)}

    X = sample(max(1, n_initial))
    y = np.asarray([objective(as_dict(row)) for row in X], dtype=float)
    history: list[tuple[dict[int, float], float]] = [(as_dict(row), float(score)) for row, score in zip(X, y)]

    try:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
    except Exception:  # pragma: no cover - depends on optional sklearn
        for row in sample(n_iter):
            score = float(objective(as_dict(row)))
            history.append((as_dict(row), score))
        best = max(history, key=lambda item: item[1])
        return best[0], history

    for _ in range(n_iter):
        kernel = ConstantKernel(1.0, constant_value_bounds="fixed") * Matern(nu=2.5) + WhiteKernel(noise_level=1e-6)
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=seed)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp.fit(X, y)
        C = sample(candidates_per_iter)
        mu, sigma = gp.predict(C, return_std=True)
        acquisition = mu + 0.15 * sigma
        row = C[int(np.argmax(acquisition))]
        score = float(objective(as_dict(row)))
        X = np.vstack([X, row])
        y = np.append(y, score)
        history.append((as_dict(row), score))

    best = max(history, key=lambda item: item[1])
    return best[0], history
