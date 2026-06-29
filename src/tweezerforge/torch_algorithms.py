from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

try:  # Optional dependency: keep the package importable without torch.
    import torch
except ImportError:  # pragma: no cover - tested only when torch is installed
    torch = None  # type: ignore[assignment]


def _require_torch():
    if torch is None:  # pragma: no cover
        raise ImportError(
            "PyTorch is required for tweezerforge.torch_algorithms. "
            "Install with `python -m pip install -e .[torch]`."
        )
    return torch


def _to_tensor(x: Any, *, device: str | Any | None = None, dtype: Any | None = None):
    t = _require_torch()
    if dtype is None:
        dtype = t.float32
    return t.as_tensor(x, dtype=dtype, device=device)


def normalize_amplitude_torch(amplitude: Any, eps: float = 1e-12):
    """Normalize an amplitude tensor to unit L2 norm."""
    t = _require_torch()
    amp = amplitude if t.is_tensor(amplitude) else _to_tensor(amplitude)
    norm = t.linalg.norm(amp)
    return amp / t.clamp(norm, min=eps)


def fft2c_torch(field: Any, norm: str = "ortho"):
    """Centered 2D FFT using ``torch.fft``."""
    t = _require_torch()
    return t.fft.fftshift(t.fft.fft2(t.fft.fftshift(field), norm=norm))


def ifft2c_torch(field: Any, norm: str = "ortho"):
    """Centered inverse 2D FFT using ``torch.fft``."""
    t = _require_torch()
    return t.fft.ifftshift(t.fft.ifft2(t.fft.ifftshift(field), norm=norm))


def farfield_amplitude_torch(phase: Any, amplitude: Any | float = 1.0):
    """Return normalized far-field amplitude for a phase-only SLM mask."""
    t = _require_torch()
    if not t.is_tensor(phase):
        phase = _to_tensor(phase)
    if not t.is_tensor(amplitude):
        amplitude = _to_tensor(amplitude, device=phase.device, dtype=phase.dtype)
    field = amplitude * t.exp(1j * phase)
    amp = t.abs(fft2c_torch(field))
    return normalize_amplitude_torch(amp)


@dataclass
class TorchGerchbergSaxton:
    """PyTorch implementation of Gerchberg-Saxton phase retrieval.

    The class mirrors the NumPy reference implementation but keeps tensors on
    the requested device. It is useful for large SLM grids, CUDA experiments,
    and future autograd-based loss functions.
    """

    target_amplitude: Any
    input_amplitude: Any | None = None
    seed: int | None = 0
    device: str | Any | None = None
    dtype: Any | None = None

    def __post_init__(self) -> None:
        t = _require_torch()
        if self.dtype is None:
            self.dtype = t.float32
        self.target_amplitude = normalize_amplitude_torch(
            _to_tensor(self.target_amplitude, device=self.device, dtype=self.dtype)
        )
        if self.input_amplitude is None:
            self.input_amplitude = t.ones_like(self.target_amplitude)
        else:
            self.input_amplitude = normalize_amplitude_torch(
                _to_tensor(self.input_amplitude, device=self.target_amplitude.device, dtype=self.dtype)
            )
        if tuple(self.input_amplitude.shape) != tuple(self.target_amplitude.shape):
            raise ValueError("input_amplitude and target_amplitude must have the same shape")

    def solve(self, n_iter: int = 80, random_init: bool = True):
        """Return ``(phase, loss_history)`` as torch tensors.

        ``phase`` is a tensor on the solver device. ``loss_history`` is a Python
        list of floats for easy plotting/logging.
        """
        t = _require_torch()
        if self.seed is not None:
            generator = t.Generator(device=self.target_amplitude.device)
            generator.manual_seed(self.seed)
        else:
            generator = None

        if random_init:
            phase = 2 * np.pi * t.rand(
                self.target_amplitude.shape,
                device=self.target_amplitude.device,
                dtype=self.dtype,
                generator=generator,
            ) - np.pi
        else:
            phase = t.zeros_like(self.target_amplitude)

        loss_history: list[float] = []
        for _ in range(n_iter):
            near = self.input_amplitude * t.exp(1j * phase)
            far = fft2c_torch(near)
            far_phase = t.angle(far)
            current_amp = normalize_amplitude_torch(t.abs(far))
            loss_history.append(float(t.mean((current_amp - self.target_amplitude) ** 2).detach().cpu()))
            far_constrained = self.target_amplitude * t.exp(1j * far_phase)
            near_back = ifft2c_torch(far_constrained)
            phase = t.angle(near_back)

        return phase, loss_history


def torch_weighted_gerchberg_saxton(
    target_amplitude: Any,
    spot_centers: Any,
    n_iter: int = 80,
    feedback_power: float = 0.7,
    window_radius: int = 4,
    seed: int | None = 0,
    device: str | Any | None = None,
):
    """Weighted GS simulation loop implemented with torch tensors.

    This is a compact analogue of camera-feedback WGS: after each short GS run,
    it estimates per-site intensity and reweights the target around each site.
    """
    t = _require_torch()
    target = normalize_amplitude_torch(_to_tensor(target_amplitude, device=device))
    centers = t.as_tensor(spot_centers, dtype=t.long, device=target.device)
    weights = t.ones((centers.shape[0],), dtype=target.dtype, device=target.device)
    loss_all: list[float] = []
    phase = None

    for outer in range(max(1, n_iter // 10)):
        gs = TorchGerchbergSaxton(target, seed=None if seed is None else seed + outer, device=target.device)
        phase, losses = gs.solve(n_iter=10, random_init=phase is None)
        loss_all.extend(losses)
        far_intensity = t.abs(fft2c_torch(t.exp(1j * phase))) ** 2
        measured = []
        for cy, cx in centers.detach().cpu().numpy():
            y0, y1 = max(0, cy - window_radius), min(far_intensity.shape[0], cy + window_radius + 1)
            x0, x1 = max(0, cx - window_radius), min(far_intensity.shape[1], cx + window_radius + 1)
            measured.append(t.max(far_intensity[y0:y1, x0:x1]))
        measured_t = t.stack(measured).clamp_min(1e-12)
        weights = weights * (measured_t.mean() / measured_t) ** feedback_power
        weights = weights / weights.mean()

        target = target.clone()
        for (cy, cx), w in zip(centers.detach().cpu().numpy(), weights):
            target[max(0, cy-window_radius):cy+window_radius+1, max(0, cx-window_radius):cx+window_radius+1] *= w
        target = normalize_amplitude_torch(target)

    if phase is None:  # pragma: no cover
        raise RuntimeError("GS loop did not run")
    return phase, weights, loss_all
