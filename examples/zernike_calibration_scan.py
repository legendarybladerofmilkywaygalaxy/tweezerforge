"""Toy Zernike calibration scan.

The objective below is synthetic. In the lab, replace it with a function that
writes a hologram, captures a camera image, fits trap metrics, and returns a
scalar quality score.
"""

from __future__ import annotations

import numpy as np

from tweezerforge.calibration import scan_zernike_mode, bayesian_optimize_zernike


def synthetic_objective(coeffs: dict[int, float]) -> float:
    target = {4: -0.12, 5: 0.08, 6: 0.03}
    score = 1.0
    for mode, value in coeffs.items():
        score -= (value - target.get(mode, 0.0)) ** 2
    return score


def main() -> None:
    coeff_grid = np.linspace(-0.3, 0.3, 13)
    scan = scan_zernike_mode(synthetic_objective, mode_index=5, coefficients=coeff_grid)
    print("best measured coefficient:", scan.best_coefficient)
    print("fitted optimum:", scan.fitted_optimum)

    best, history = bayesian_optimize_zernike(
        synthetic_objective,
        modes=[4, 5, 6],
        bounds={4: (-0.3, 0.3), 5: (-0.3, 0.3), 6: (-0.3, 0.3)},
        n_initial=6,
        n_iter=8,
        seed=3,
    )
    print("best multi-mode coefficients:", best)
    print("evaluations:", len(history))


if __name__ == "__main__":
    main()
