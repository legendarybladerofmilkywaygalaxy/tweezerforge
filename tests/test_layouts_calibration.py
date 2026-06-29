from __future__ import annotations

import numpy as np

from tweezerforge.calibration import parabolic_optimum, scan_zernike_mode
from tweezerforge.layouts import checkerboard_lattice, interleaved_rectangular_lattices, surface_code_patch


def test_interleaved_lattice_shapes() -> None:
    layout = interleaved_rectangular_lattices(3, 4, pitch=10, center=(50, 60))
    assert layout.bright.shape == (12, 2)
    assert layout.dark.shape == (12, 2)
    assert np.allclose(layout.dark - layout.bright, [5, 5])


def test_checkerboard_counts() -> None:
    layout = checkerboard_lattice(3, 3, pitch=10, center=(0, 0))
    assert len(layout.bright) == 5
    assert len(layout.dark) == 4


def test_surface_code_patch_counts() -> None:
    patch = surface_code_patch(distance=5, pitch=10, center=(0, 0))
    assert patch["data"].shape == (25, 2)
    assert patch["x_checks"].shape[1] == 2
    assert patch["z_checks"].shape[1] == 2
    assert len(patch["x_checks"]) + len(patch["z_checks"]) == 16


def test_parabolic_optimum() -> None:
    x = np.linspace(-1, 1, 11)
    y = 1 - (x - 0.25) ** 2
    optimum, fit = parabolic_optimum(x, y)
    assert abs(optimum - 0.25) < 1e-6
    assert fit["r_squared"] > 0.999


def test_scan_zernike_mode() -> None:
    def objective(coeffs: dict[int, float]) -> float:
        c = coeffs[5]
        return 1 - (c + 0.2) ** 2

    result = scan_zernike_mode(objective, 5, np.linspace(-0.5, 0.5, 11))
    assert result.mode_index == 5
    assert abs(result.fitted_optimum + 0.2) < 1e-6
