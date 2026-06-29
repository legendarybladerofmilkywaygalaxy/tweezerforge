from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import optimize, ndimage

Array = np.ndarray


@dataclass(frozen=True)
class GaussianFit:
    amplitude: float
    sigma_x: float
    sigma_y: float
    center_x: float
    center_y: float
    offset: float
    rmse: float
    r_squared: float


def uniformity_score(values: Array) -> float:
    """Return ``1 - (max-min)/(max+min)`` for positive metrics.

    A score of 1.0 is perfectly uniform. This matches the style used in the
    report for intensity/waist/position uniformity.
    """
    values = np.asarray(values, dtype=float)
    vmax = float(np.max(values))
    vmin = float(np.min(values))
    denom = vmax + vmin
    if denom <= 0:
        return float("nan")
    return 1.0 - (vmax - vmin) / denom


def _gaussian_model(coords, amp, sx, sy, x0, y0, offset):
    x, y = coords
    return offset + amp * np.exp(-0.5 * (((x - x0) / sx) ** 2 + ((y - y0) / sy) ** 2))


def fit_gaussian_2d(image: Array) -> GaussianFit:
    """Fit a 2D Gaussian spot and return compact quality metrics."""
    img = np.asarray(image, dtype=float)
    h, w = img.shape
    y, x = np.mgrid[:h, :w]
    offset0 = float(np.percentile(img, 5))
    amp0 = float(img.max() - offset0)
    cy0, cx0 = ndimage.center_of_mass(np.maximum(img - offset0, 0) + 1e-12)
    p0 = [max(amp0, 1e-6), max(w / 10, 1.0), max(h / 10, 1.0), cx0, cy0, offset0]
    bounds = ([0, 1e-6, 1e-6, 0, 0, -np.inf], [np.inf, w, h, w - 1, h - 1, np.inf])
    popt, _ = optimize.curve_fit(_gaussian_model, (x.ravel(), y.ravel()), img.ravel(), p0=p0, bounds=bounds, maxfev=20000)
    pred = _gaussian_model((x.ravel(), y.ravel()), *popt)
    resid = img.ravel() - pred
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((img.ravel() - img.mean()) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return GaussianFit(*map(float, popt), rmse=rmse, r_squared=r2)


def _bottle_model(coords, amplitude, radius, x0, y0, offset):
    x, y = coords
    r = np.sqrt((x - x0) ** 2 + (y - y0) ** 2)
    return offset + amplitude * (r ** 4) * np.exp(-(r ** 2) / (radius ** 2))


def fit_bottle_beam(image: Array, approx_center: tuple[float, float] | None = None) -> dict[str, float]:
    """Fit a dark-center bottle-beam profile ``B + A r^4 exp(-r^2/w^2)``."""
    img = np.asarray(image, dtype=float)
    h, w = img.shape
    y, x = np.mgrid[:h, :w]
    offset0 = float(np.percentile(img, 5))
    if approx_center is None:
        cy0, cx0 = ndimage.center_of_mass(np.maximum(img - offset0, 0) + 1e-12)
    else:
        cx0, cy0 = approx_center
    p0 = [max(float(img.max() - offset0), 1e-6), min(h, w) / 5, cx0, cy0, offset0]
    bounds = ([0, 1e-6, 0, 0, -np.inf], [np.inf, max(h, w), w - 1, h - 1, np.inf])
    popt, _ = optimize.curve_fit(_bottle_model, (x.ravel(), y.ravel()), img.ravel(), p0=p0, bounds=bounds, maxfev=30000)
    pred = _bottle_model((x.ravel(), y.ravel()), *popt)
    resid = img.ravel() - pred
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((img.ravel() - img.mean()) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {
        "amplitude": float(popt[0]), "radius": float(popt[1]), "center_x": float(popt[2]),
        "center_y": float(popt[3]), "offset": float(popt[4]), "rmse": rmse, "r_squared": r2,
    }
