from tweezerforge.targets import rectangular_lattice, spot_array_target
from tweezerforge.algorithms import GerchbergSaxton


def test_gs_loss_decreases():
    centers = rectangular_lattice(2, 2, pitch=18, center=(64, 64))
    target = spot_array_target((128, 128), centers, sigma=2)
    _, loss = GerchbergSaxton(target, seed=1).solve(n_iter=20)
    assert loss[-1] <= loss[0]
