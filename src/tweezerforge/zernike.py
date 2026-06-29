from __future__ import annotations

from functools import lru_cache
from math import factorial
import numpy as np

Array = np.ndarray


def _noll_to_nm(j: int) -> tuple[int, int]:
    """Convert one-indexed Noll index to ``(n, m)``.

    This compact implementation covers the low-order modes most often used in
    SLM alignment/calibration workflows.
    """
    table = {
        1: (0, 0), 2: (1, -1), 3: (1, 1), 4: (2, -2), 5: (2, 0), 6: (2, 2),
        7: (3, -3), 8: (3, -1), 9: (3, 1), 10: (3, 3), 11: (4, -4),
        12: (4, -2), 13: (4, 0), 14: (4, 2), 15: (4, 4),
    }
    if j not in table:
        raise ValueError(f"Noll index {j} not in compact table; extend _noll_to_nm for higher modes")
    return table[j]


def _radial(n: int, m_abs: int, rho: Array) -> Array:
    out = np.zeros_like(rho, dtype=float)
    for k in range((n - m_abs) // 2 + 1):
        coeff = (-1) ** k * factorial(n - k) / (
            factorial(k) * factorial((n + m_abs) // 2 - k) * factorial((n - m_abs) // 2 - k)
        )
        out += coeff * rho ** (n - 2 * k)
    return out


def zernike(shape: tuple[int, int], noll_index: int, radius: float | None = None) -> Array:
    """Generate a low-order Zernike phase mode on a rectangular grid."""
    h, w = shape
    y, x = np.mgrid[:h, :w]
    cy, cx = (h - 1) / 2, (w - 1) / 2
    radius = radius or min(h, w) / 2
    xn = (x - cx) / radius
    yn = (y - cy) / radius
    rho = np.sqrt(xn ** 2 + yn ** 2)
    theta = np.arctan2(yn, xn)
    n, m = _noll_to_nm(noll_index)
    R = _radial(n, abs(m), rho)
    if m < 0:
        mode = R * np.sin(abs(m) * theta)
    elif m > 0:
        mode = R * np.cos(m * theta)
    else:
        mode = R
    mode = np.where(rho <= 1, mode, 0.0)
    return mode


def zernike_sum(shape: tuple[int, int], weights: dict[int, float]) -> Array:
    """Weighted sum of Zernike modes indexed by one-indexed Noll IDs."""
    phase = np.zeros(shape, dtype=float)
    for idx, weight in weights.items():
        phase += float(weight) * zernike(shape, int(idx))
    return phase
