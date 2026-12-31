import numpy as np

from exochem.physics.aerosol import droplet_rainout

SAT = np.ones(8)
RATE = 1.0 / (4.0 * 86400.0)


def test_rain_reaches_from_the_ground_to_the_top_of_the_lowest_cloud():
    water = np.array([0.5, 0.5, 1.0, 1.001, 0.4, 0.4, 1.0, 0.1])   # cloud in layers 2-3, another at 6
    np.testing.assert_allclose(droplet_rainout(water, SAT, 4.0), [RATE] * 4 + [0.0] * 4)


def test_saturated_to_the_top():
    np.testing.assert_allclose(droplet_rainout(SAT, SAT, 4.0), RATE)


def test_no_rain():
    dry = np.full(8, 0.5)
    assert not droplet_rainout(dry, SAT, 4.0).any()                         # never saturated
    assert not droplet_rainout(SAT, SAT, 0.0).any()                         # switched off
    assert not droplet_rainout(SAT, np.full(8, np.inf), 4.0).any()          # water condensation switched off
    assert not droplet_rainout(np.zeros(8), np.zeros(8), 4.0).any()         # no water
