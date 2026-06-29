from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .propagation import fft2c, ifft2c
from .targets import normalize_amplitude

Array = np.ndarray


@dataclass
class GerchbergSaxton:
    """Gerchberg-Saxton phase retrieval for phase-only holograms.

    This implementation is hardware-free and therefore suitable for unit tests,
    demos, and reproducible examples. Camera-in-the-loop variants can reuse the
    returned far-field phase and replace the amplitude constraint with measured
    camera amplitudes.
    """

    target_amplitude: Array
    input_amplitude: Array | None = None
    seed: int | None = 0

    def __post_init__(self) -> None:
        self.target_amplitude = normalize_amplitude(np.asarray(self.target_amplitude, dtype=float))
        if self.input_amplitude is None:
            self.input_amplitude = np.ones_like(self.target_amplitude, dtype=float)
        self.input_amplitude = normalize_amplitude(np.asarray(self.input_amplitude, dtype=float))
        if self.input_amplitude.shape != self.target_amplitude.shape:
            raise ValueError("input_amplitude and target_amplitude must have the same shape")

    def solve(self, n_iter: int = 80, random_init: bool = True) -> tuple[Array, list[float]]:
        """Return ``(phase, loss_history)``.

        Loss is the mean-squared error between normalized far-field amplitudes.
        """
        rng = np.random.default_rng(self.seed)
        if random_init:
            phase = rng.uniform(-np.pi, np.pi, size=self.target_amplitude.shape)
        else:
            phase = np.zeros_like(self.target_amplitude)

        loss_history: list[float] = []
        for _ in range(n_iter):
            near = self.input_amplitude * np.exp(1j * phase)
            far = fft2c(near)
            far_phase = np.angle(far)
            current_amp = normalize_amplitude(np.abs(far))
            loss_history.append(float(np.mean((current_amp - self.target_amplitude) ** 2)))

            far_constrained = self.target_amplitude * np.exp(1j * far_phase)
            near_back = ifft2c(far_constrained)
            phase = np.angle(near_back)

        return phase, loss_history


def weighted_gerchberg_saxton(
    target_amplitude: Array,
    spot_centers: Array,
    n_iter: int = 80,
    feedback_power: float = 0.7,
    window_radius: int = 4,
    seed: int | None = 0,
) -> tuple[Array, Array, list[float]]:
    """Simple weighted GS loop for spot-array uniformity.

    The routine estimates intensity at each spot center, updates per-site target
    weights, and reruns a short GS step. It is a compact simulation analogue of
    camera-feedback weighted GS used in SLM optical tweezer systems.
    """
    target = normalize_amplitude(target_amplitude)
    weights = np.ones(len(spot_centers), dtype=float)
    loss_all: list[float] = []
    phase = None

    for outer in range(max(1, n_iter // 10)):
        gs = GerchbergSaxton(target, seed=None if seed is None else seed + outer)
        phase, losses = gs.solve(n_iter=10, random_init=phase is None)
        loss_all.extend(losses)
        far_intensity = np.abs(fft2c(np.exp(1j * phase))) ** 2
        measured = []
        for cy, cx in np.asarray(spot_centers, dtype=int):
            y0, y1 = max(0, cy - window_radius), min(far_intensity.shape[0], cy + window_radius + 1)
            x0, x1 = max(0, cx - window_radius), min(far_intensity.shape[1], cx + window_radius + 1)
            measured.append(float(far_intensity[y0:y1, x0:x1].max()))
        measured = np.asarray(measured)
        measured = np.maximum(measured, 1e-12)
        weights *= (measured.mean() / measured) ** feedback_power
        weights /= weights.mean()
        # Reweight target near each center.
        target = target.copy()
        for (cy, cx), w in zip(np.asarray(spot_centers, dtype=int), weights):
            target[max(0, cy-window_radius):cy+window_radius+1, max(0, cx-window_radius):cx+window_radius+1] *= w
        target = normalize_amplitude(target)

    assert phase is not None
    return phase, weights, loss_all
