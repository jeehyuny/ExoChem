"""``solver.minnum`` and ``solver.minmix`` set the density below which a species does not limit the step."""
import numpy as np

from exochem.config import Solver
from exochem.simulate import density_floor


def test_zero_turns_the_mixing_ratio_floor_off():
    floor = density_floor(Solver(minnum=1.0e4, minmix=0.0), np.array([1.0e21, 1.0e12]))
    assert np.array_equal(floor, [[1.0e4], [1.0e4]])


def test_mixing_ratio_floor_applies_where_it_is_larger():
    floor = density_floor(Solver(minnum=1.0e4, minmix=1.0e-14), np.array([1.0e21, 1.0e12]))
    assert np.allclose(floor, [[1.0e7], [1.0e4]])


def test_default():
    assert Solver().minmix == 1.0e-15
