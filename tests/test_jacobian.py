"""The assembled chemistry Jacobian against automatic differentiation of the source term."""
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from exochem.chemistry.kinetics import NH4SH_RAMP, Kinetics, Layout, nh4sh_excess
from exochem.physics.atmosphere import KBOLTZMANN, ammonia_saturation, sulfur_saturation

NSP, NL, NR, NP = 9, 4, 40, 7


def _random_problem(water_x, seed):
    rng = np.random.default_rng(seed)
    # NSP is the padding slot (a missing third reactant/product); duplicates such as A + A occur by chance and by design
    react = rng.integers(0, NSP, size=(NR, 3))
    prod = rng.integers(0, NSP, size=(NR, 3))
    react[::2, 2] = NSP
    prod[::3, 1:] = NSP
    react[0] = (1, 1, 1)
    prod[1] = (2, 2, NSP)
    react[2], prod[2] = (3, 4, NSP), (3, 5, NSP)                   # the same species on both sides
    p_react = rng.integers(0, NSP, size=NP)
    p_prod = rng.integers(0, NSP, size=(NP, 3))
    p_prod[:, 2] = NSP
    net = SimpleNamespace(react=react, prod=prod, p_react=p_react, p_prod=p_prod,
                          kf=rng.uniform(0.1, 2.0, (NL, NR)), kr=rng.uniform(0.1, 2.0, (NL, NR)))
    xcols = np.array([0, 1, 2, 3, 5, 6])                           # species 4, 7 constant, 8 fast
    lay = Layout(nsp=NSP, xcols=xcols, ccols=np.array([4, 7]), fcols=np.array([8]), water_x=water_x)
    args = (jnp.asarray(rng.uniform(0.5, 2.0, (NL, len(xcols)))), jnp.asarray(rng.uniform(0.5, 2.0, (NL, 2))),
            jnp.asarray(rng.uniform(0.5, 2.0, (NL, 1))), jnp.asarray(rng.uniform(0.1, 1.0, (NL, NP))),
            jnp.asarray(rng.uniform(0.0, 0.5, (NL, NSP))),                                       # rain-out rates
            jnp.asarray(rng.uniform(0.1, 1.0, NL)), jnp.asarray(np.array([0.1, 10.0, 0.1, 10.0])))  # tcond, nsat
    return Kinetics(net, lay), args


@pytest.mark.parametrize("water_x", [2, -1])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_automatic_differentiation(water_x, seed):
    kin, args = _random_problem(water_x, seed)
    y, c, f, J, rain, tcond, nsat = args
    source, jac = kin.source_and_jacobian(y, c, f, J, rain, tcond, nsat)
    reference = kin.jacobian_autodiff(y, c, f, J, rain, tcond, nsat)
    np.testing.assert_allclose(np.asarray(jac), np.asarray(reference), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(source), np.asarray(kin.source(y, c, f, J, rain, tcond, nsat)), rtol=1e-12)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_nh4sh_condensation(seed):
    """Equal loss of NH3 and H2S where supersaturated, and the Jacobian still matches autodiff."""
    kin, args = _random_problem(-1, seed)
    with_nh4sh = Kinetics(kin.net, Layout(**{**vars(kin.lay), "nh3_x": 1, "h2s_x": 3}))
    with_nh4sh.ksp = jnp.asarray(np.array([0.1, 100.0, 0.1, 100.0]))     # supersaturated in layers 0 and 2
    y, tcond = np.asarray(args[0]), np.asarray(args[5])
    extra = np.asarray(with_nh4sh.source(*args)) - np.asarray(kin.source(*args))
    loss = np.where(y[:, 1] * y[:, 3] > np.asarray(with_nh4sh.ksp), tcond * (y[:, 1] * y[:, 3] - np.asarray(with_nh4sh.ksp)), 0.0)
    assert loss[0] > 0 and loss[1] == 0
    np.testing.assert_allclose(extra[:, 1], -loss, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(extra[:, 3], -loss, rtol=1e-6, atol=1e-6)
    jac = with_nh4sh.source_and_jacobian(*args)[1]
    np.testing.assert_allclose(np.asarray(jac), np.asarray(with_nh4sh.jacobian_autodiff(*args)), rtol=1e-10, atol=1e-12)


def test_nh4sh_switch_is_smooth():
    """Exact away from saturation, continuous in value and slope at the ends of the ramp, and off for ksp = inf."""
    ksp, w = 100.0, 100.0 * NH4SH_RAMP
    product = jnp.asarray([50.0, ksp - w, ksp, ksp + w, 150.0])
    value, slope = (np.asarray(a) for a in nh4sh_excess(product, 1.0, ksp))
    np.testing.assert_allclose(value, [0.0, 0.0, w / 4, w, 50.0], atol=1e-12)
    np.testing.assert_allclose(slope, [0.0, 0.0, 0.5, 1.0, 1.0], atol=1e-12)
    assert all(float(a) == 0.0 for a in nh4sh_excess(1e10, 1e10, jnp.inf))


@pytest.mark.parametrize("seed", [0, 1])
def test_nh4sh_jacobian_inside_the_ramp(seed):
    kin, args = _random_problem(-1, seed)
    cloud = Kinetics(kin.net, Layout(**{**vars(kin.lay), "nh3_x": 1, "h2s_x": 3}))
    y = np.asarray(args[0])
    cloud.ksp = jnp.asarray(y[:, 1] * y[:, 3] * (1.0 + 0.3 * NH4SH_RAMP))     # every layer on the ramp
    jac = cloud.source_and_jacobian(*args)[1]
    np.testing.assert_allclose(np.asarray(jac), np.asarray(cloud.jacobian_autodiff(*args)), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("where", [1.0 + 0.3 * NH4SH_RAMP, 5.0])     # on the ramp, and well supersaturated
def test_pure_condensation_jacobian(where):
    """A pure condensate removes its own gas alone, and its derivative matches automatic differentiation."""
    kin, args = _random_problem(-1, 0)
    cloud = Kinetics(kin.net, kin.lay)
    y = np.asarray(args[0])
    sat = np.full(y.shape, np.inf)
    sat[:, 1] = y[:, 1] / where
    cloud.sat = jnp.asarray(sat)
    source, jac = cloud.source_and_jacobian(*args)
    change = np.asarray(source) - np.asarray(kin.source(*args))
    assert np.all(change[:, 1] < 0) and np.allclose(np.delete(change, 1, axis=1), 0.0)
    np.testing.assert_allclose(np.asarray(jac), np.asarray(cloud.jacobian_autodiff(*args)), rtol=1e-10, atol=1e-12)


def test_ammonia_saturation_pressure():
    """Near the measured triple point (195.4 K, 6.1 kPa) and normal boiling point (239.8 K, 101 kPa)."""
    t = np.array([195.4, 239.8, 500.0])
    n = ammonia_saturation(SimpleNamespace(tl=t))
    np.testing.assert_allclose(n[:2] * 1e6 * KBOLTZMANN * t[:2], [6.1e3, 1.013e5], rtol=0.1)
    assert np.isinf(n[2])


def test_sulfur_saturation_pressure():
    """S8 over sulfur is below 1e-3 Pa at 298 K, and vanishingly small in a cold cloud deck."""
    t = np.array([150.0, 298.15])
    pa = sulfur_saturation(SimpleNamespace(tl=t)) * 1e6 * KBOLTZMANN * t
    assert pa[0] < 1e-15 and 2e-4 < pa[1] < 1e-3
