from __future__ import annotations

import numpy as np

Array = np.ndarray


def normalize_amplitude(amplitude: Array, eps: float = 1e-12) -> Array:
    """Normalize an amplitude image to unit L2 norm."""
    amplitude = np.asarray(amplitude, dtype=float)
    norm = np.linalg.norm(amplitude)
    return amplitude / max(norm, eps)


def gaussian_spot(shape: tuple[int, int], center: tuple[float, float], sigma: float | tuple[float, float]) -> Array:
    """Create a 2D Gaussian amplitude spot.

    ``center`` is ``(y, x)`` in pixel coordinates.
    """
    h, w = shape
    cy, cx = center
    if isinstance(sigma, tuple):
        sy, sx = sigma
    else:
        sy = sx = sigma
    y, x = np.mgrid[:h, :w]
    return np.exp(-0.5 * (((y - cy) / sy) ** 2 + ((x - cx) / sx) ** 2))


def spot_array_target(
    shape: tuple[int, int],
    centers: Array,
    sigma: float = 2.0,
    weights: Array | None = None,
    normalize: bool = True,
) -> Array:
    """Target amplitude for an optical tweezer array.

    Parameters
    ----------
    shape:
        Target image shape ``(height, width)``.
    centers:
        Array of ``(y, x)`` coordinates. This convention is explicit to avoid
        camera/array indexing ambiguity.
    sigma:
        Gaussian width used to make finite-sized diffraction-limited targets.
    weights:
        Optional per-site amplitudes.
    normalize:
        Whether to L2-normalize the final target.
    """
    centers = np.asarray(centers, dtype=float)
    if centers.ndim != 2 or centers.shape[1] != 2:
        raise ValueError("centers must have shape (n_spots, 2) with (y, x) coordinates")
    weights = np.ones(len(centers)) if weights is None else np.asarray(weights, dtype=float)
    if len(weights) != len(centers):
        raise ValueError("weights must match the number of centers")

    target = np.zeros(shape, dtype=float)
    for (cy, cx), weight in zip(centers, weights):
        target += weight * gaussian_spot(shape, (cy, cx), sigma)
    return normalize_amplitude(target) if normalize else target


def rectangular_lattice(
    rows: int,
    cols: int,
    pitch: float,
    center: tuple[float, float],
) -> Array:
    """Return ``(y, x)`` coordinates for a rectangular tweezer lattice."""
    cy, cx = center
    ys = cy + (np.arange(rows) - (rows - 1) / 2) * pitch
    xs = cx + (np.arange(cols) - (cols - 1) / 2) * pitch
    return np.array([(y, x) for y in ys for x in xs], dtype=float)


def bottle_beam_target(
    shape: tuple[int, int],
    center: tuple[float, float] | None = None,
    radius: float = 36.0,
    order: int = 4,
    background: float = 0.0,
    normalize: bool = True,
) -> Array:
    """Dark-center bottle-beam amplitude target.

    The profile is proportional to ``r**order * exp(-r**2 / radius**2)`` with
    a controllable background offset. It is a compact numerical target for
    fitting and phase retrieval experiments.
    """
    h, w = shape
    cy, cx = center if center is not None else ((h - 1) / 2, (w - 1) / 2)
    y, x = np.mgrid[:h, :w]
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    profile = background + (r ** order) * np.exp(-(r ** 2) / (radius ** 2))
    if profile.max() > 0:
        profile = profile / profile.max()
    return normalize_amplitude(profile) if normalize else profile
