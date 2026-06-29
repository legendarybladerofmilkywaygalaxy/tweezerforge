"""Run Gerchberg-Saxton on CPU/GPU with PyTorch.

Usage:
    python examples/pytorch_gs_tweezer_array.py
"""

from __future__ import annotations

import numpy as np

from tweezerforge.targets import rectangular_lattice, spot_array_target
from tweezerforge.torch_algorithms import TorchGerchbergSaxton, farfield_amplitude_torch


def main() -> None:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("Install torch with `python -m pip install -e .[torch]`.") from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    shape = (256, 256)
    centers = rectangular_lattice(4, 4, pitch=34, center=(128, 128))
    target = spot_array_target(shape, centers, sigma=1.8)

    solver = TorchGerchbergSaxton(target, seed=11, device=device)
    phase, loss = solver.solve(n_iter=80)
    recon = farfield_amplitude_torch(phase)

    print(f"device={device}")
    print(f"final_loss={loss[-1]:.6e}")
    print(f"phase_shape={tuple(phase.shape)} recon_norm={float(torch.linalg.norm(recon)):.4f}")


if __name__ == "__main__":
    main()
