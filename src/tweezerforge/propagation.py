from __future__ import annotations

import numpy as np

Array = np.ndarray


def fft2c(field: Array, norm: str = "ortho") -> Array:
    """Centered 2D FFT used for near-field to far-field propagation."""
    return np.fft.fftshift(np.fft.fft2(np.fft.fftshift(field), norm=norm))


def ifft2c(field: Array, norm: str = "ortho") -> Array:
    """Centered inverse 2D FFT."""
    return np.fft.ifftshift(np.fft.ifft2(np.fft.ifftshift(field), norm=norm))


def phase_to_field(phase: Array, amplitude: Array | float = 1.0) -> Array:
    """Convert a phase-only SLM mask into a complex near-field."""
    return np.asarray(amplitude) * np.exp(1j * np.asarray(phase))


def farfield_amplitude(phase: Array, amplitude: Array | float = 1.0) -> Array:
    """Return normalized far-field amplitude for a phase-only SLM mask."""
    field = phase_to_field(phase, amplitude)
    amp = np.abs(fft2c(field))
    norm = np.linalg.norm(amp)
    return amp / norm if norm > 0 else amp


def quadratic_lens_phase(shape: tuple[int, int], strength: float, center: tuple[float, float] | None = None) -> Array:
    """Create a simple quadratic phase used for axial focus sweeps.

    Parameters
    ----------
    shape:
        Array shape as ``(height, width)``.
    strength:
        Dimensionless phase curvature. Positive/negative values sweep the focus.
    center:
        Optional ``(y, x)`` center. Defaults to the image center.
    """
    h, w = shape
    cy, cx = center if center is not None else ((h - 1) / 2, (w - 1) / 2)
    y, x = np.mgrid[:h, :w]
    return strength * ((x - cx) ** 2 + (y - cy) ** 2)
