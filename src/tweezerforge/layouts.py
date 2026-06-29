from __future__ import annotations

from dataclasses import dataclass
import numpy as np

Array = np.ndarray


@dataclass(frozen=True)
class InterleavedLayout:
    """Coordinates for two interleaved trap families.

    Coordinates use the image convention ``(y, x)``. The names ``bright`` and
    ``dark`` are only labels; the caller decides whether each family becomes a
    tweezer target, a bottle-beam target, or another structured-light pattern.
    """

    bright: Array
    dark: Array


def interleaved_rectangular_lattices(
    rows: int,
    cols: int,
    pitch: float,
    center: tuple[float, float],
    offset_fraction: tuple[float, float] = (0.5, 0.5),
) -> InterleavedLayout:
    """Return two rectangular lattices offset by a fraction of the pitch."""
    cy, cx = center
    ys = cy + (np.arange(rows) - (rows - 1) / 2) * pitch
    xs = cx + (np.arange(cols) - (cols - 1) / 2) * pitch
    bright = np.array([(y, x) for y in ys for x in xs], dtype=float)
    dy, dx = offset_fraction
    dark = bright + np.array([dy * pitch, dx * pitch], dtype=float)
    return InterleavedLayout(bright=bright, dark=dark)


def checkerboard_lattice(
    rows: int,
    cols: int,
    pitch: float,
    center: tuple[float, float],
) -> InterleavedLayout:
    """Split a rectangular grid into checkerboard sublattices.

    This is useful for quick data/ancilla or bright/dark pattern sketches.
    """
    cy, cx = center
    ys = cy + (np.arange(rows) - (rows - 1) / 2) * pitch
    xs = cx + (np.arange(cols) - (cols - 1) / 2) * pitch
    a, b = [], []
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            (a if (i + j) % 2 == 0 else b).append((y, x))
    return InterleavedLayout(bright=np.asarray(a, dtype=float), dark=np.asarray(b, dtype=float))


def surface_code_patch(
    distance: int,
    pitch: float,
    center: tuple[float, float],
) -> dict[str, Array]:
    """Generate a simple surface-code-inspired coordinate patch.

    This is a geometry helper for optical-layout prototyping, not a decoder and
    not a full quantum-error-correction simulator. Data sites live on an integer
    grid; ancilla/check sites live at plaquette centers.
    """
    if distance < 2:
        raise ValueError("distance must be at least 2")
    cy, cx = center
    offset = (distance - 1) / 2
    data = []
    for i in range(distance):
        for j in range(distance):
            data.append((cy + (i - offset) * pitch, cx + (j - offset) * pitch))

    x_checks, z_checks = [], []
    for i in range(distance - 1):
        for j in range(distance - 1):
            site = (cy + (i + 0.5 - offset) * pitch, cx + (j + 0.5 - offset) * pitch)
            (x_checks if (i + j) % 2 == 0 else z_checks).append(site)

    return {
        "data": np.asarray(data, dtype=float),
        "x_checks": np.asarray(x_checks, dtype=float),
        "z_checks": np.asarray(z_checks, dtype=float),
    }
