from __future__ import annotations

import pytest

from tweezerforge.targets import rectangular_lattice, spot_array_target


def test_torch_gs_runs_small_problem() -> None:
    torch = pytest.importorskip("torch")
    from tweezerforge.torch_algorithms import TorchGerchbergSaxton, farfield_amplitude_torch

    shape = (64, 64)
    centers = rectangular_lattice(2, 2, pitch=12, center=(32, 32))
    target = spot_array_target(shape, centers, sigma=1.5)
    phase, loss = TorchGerchbergSaxton(target, seed=0).solve(n_iter=4)
    recon = farfield_amplitude_torch(phase)

    assert tuple(phase.shape) == shape
    assert len(loss) == 4
    assert float(torch.linalg.norm(recon)) == pytest.approx(1.0, rel=1e-5)
