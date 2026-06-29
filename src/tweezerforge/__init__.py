"""TweezerForge: SLM computational holography utilities for optical tweezers and bottle beams.

The package is split into pure simulation/analysis modules and optional hardware
wrappers. Simulation code works without SLM hardware; hardware functions import
slmsuite lazily.
"""

from .targets import spot_array_target, gaussian_spot, bottle_beam_target, normalize_amplitude
from .propagation import fft2c, ifft2c, phase_to_field, farfield_amplitude
from .algorithms import GerchbergSaxton, weighted_gerchberg_saxton
from .metrics import uniformity_score, fit_gaussian_2d, fit_bottle_beam
from .zernike import zernike, zernike_sum
from .layouts import InterleavedLayout, interleaved_rectangular_lattices, checkerboard_lattice, surface_code_patch
from .calibration import scan_zernike_mode, parabolic_optimum, bayesian_optimize_zernike

__all__ = [
    "spot_array_target", "gaussian_spot", "bottle_beam_target", "normalize_amplitude",
    "fft2c", "ifft2c", "phase_to_field", "farfield_amplitude",
    "GerchbergSaxton", "weighted_gerchberg_saxton",
    "uniformity_score", "fit_gaussian_2d", "fit_bottle_beam",
    "zernike", "zernike_sum",
    "InterleavedLayout", "interleaved_rectangular_lattices", "checkerboard_lattice", "surface_code_patch",
    "scan_zernike_mode", "parabolic_optimum", "bayesian_optimize_zernike",
]

__version__ = "0.2.0"
