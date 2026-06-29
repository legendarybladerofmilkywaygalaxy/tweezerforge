import numpy as np
from tweezerforge.targets import rectangular_lattice, spot_array_target, bottle_beam_target


def test_spot_array_target_normalized():
    centers = rectangular_lattice(2, 2, pitch=20, center=(64, 64))
    target = spot_array_target((128, 128), centers, sigma=2)
    assert target.shape == (128, 128)
    assert np.isclose(np.linalg.norm(target), 1.0)


def test_bottle_beam_dark_center():
    target = bottle_beam_target((129, 129), radius=20, normalize=False)
    assert target[64, 64] < target.max() * 0.05
