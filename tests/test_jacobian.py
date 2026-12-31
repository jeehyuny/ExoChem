"""The assembled chemistry Jacobian against automatic differentiation of the source term."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exochem.chemistry.kinetics import NH4SH_RAMP, Kinetics, Layout, droplet_exchange, nh4sh_excess
from exochem.physics.atmosphere import KBOLTZMANN, ammonia_saturation, sulfur_saturation, sulfuric_acid_saturation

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


@pytest.mark.parametrize("supersaturation", [0.2, 0.999, 1.0, 5.0])   # evaporating, at saturation, condensing
def test_droplet_exchange(supersaturation):
    """Gas and droplets trade H2SO4 exactly, only rain removes it, and the Jacobian matches autodiff."""
    kin, args = _random_problem(-1, 1)
    acid = Kinetics(kin.net, Layout(**{**vars(kin.lay), "acid_x": 1, "droplet_x": 3}))
    y = np.asarray(args[0]) * 1e3
    args = (jnp.asarray(y), *args[1:])
    rain, one = 0.3, np.ones(NL)
    acid.aerosol = jnp.asarray(np.stack([y[:, 1] / supersaturation, 0.01 * one, 50.0 * one, 5.0 * one, rain * one], axis=1))
    source, jac = acid.source_and_jacobian(*args)
    change = np.asarray(source) - np.asarray(kin.source(*args))
    np.testing.assert_allclose(change[:, 1] + change[:, 3], -rain * y[:, 3], rtol=1e-6)
    assert np.allclose(np.delete(change, [1, 3], axis=1), 0.0)
    np.testing.assert_allclose(np.asarray(jac), np.asarray(acid.jacobian_autodiff(*args)), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("uptake", [0.5, 3.0])          # droplets releasing water, taking it up
def test_droplet_water(uptake):
    """Vapor and droplets trade water exactly, only rain removes it, and the Jacobian matches autodiff."""
    kin, args = _random_problem(0, 1)                        # H2O is column 0
    wet = Kinetics(kin.net, Layout(**{**vars(kin.lay), "acid_x": 1, "droplet_x": 3, "dwater_x": 4}))
    y = np.asarray(args[0]) * 1e3
    args = (jnp.asarray(y), *args[1:])
    rain, one = 0.3, np.ones(NL)
    h = uptake * y[:, 4] / y[:, 3]                           # water per H2SO4 the droplets should hold
    slope = 0.1 * h / y[:, 0]
    wet.aerosol = jnp.asarray(np.stack([y[:, 1], 0.01 * one, 50.0 * one, 5.0 * one, rain * one,
                                        h, slope, y[:, 0]], axis=1))
    dry = Kinetics(kin.net, Layout(**{**vars(kin.lay), "acid_x": 1, "droplet_x": 3}))
    dry.aerosol = wet.aerosol
    source, jac = wet.source_and_jacobian(*args)
    change = np.asarray(source) - np.asarray(dry.source(*args))
    np.testing.assert_allclose(change[:, 0] + change[:, 4], -rain * y[:, 4], rtol=1e-6)
    np.testing.assert_allclose(change[:, 0], -(y[:, 3] * h - y[:, 4]), rtol=1e-6)
    assert np.allclose(np.delete(change, [0, 4], axis=1), 0.0)
    np.testing.assert_allclose(np.asarray(jac), np.asarray(wet.jacobian_autodiff(*args)), rtol=1e-9, atol=1e-9)


def test_droplet_properties_can_change_after_compiling():
    """The droplets are updated during a run, and the compiled chemistry has to see each update."""
    kin, args = _random_problem(-1, 1)
    acid = Kinetics(kin.net, Layout(**{**vars(kin.lay), "acid_x": 1, "droplet_x": 3}))
    one = np.ones(NL)
    for saturation in (0.5, 5.0):                                  # the first call compiles
        acid.aerosol = jnp.asarray(np.stack([saturation * one, 0.01 * one, 50.0 * one, 5.0 * one, 0.3 * one], axis=1))
        reference = jax.vmap(acid._local)(*acid._args(*args))
        np.testing.assert_allclose(np.asarray(acid.source(*args)), np.asarray(reference), rtol=1e-10, atol=1e-10)
        source, jac = acid.source_and_jacobian(*args)
        np.testing.assert_allclose(np.asarray(source), np.asarray(reference), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(np.asarray(jac), np.asarray(acid.jacobian_autodiff(*args)), rtol=1e-9, atol=1e-9)


def test_evaporation_is_limited_by_the_droplets():
    """Far below saturation the droplets lose what they hold, without cancellation errors, and empty ones lose nothing."""
    aer = jnp.asarray([1e22, 1e-3, 1e7, 5.0, 0.0])
    into = droplet_exchange(0.0, jnp.asarray([0.0, 1e8]), aer)[0]
    assert abs(float(into[0])) < 1e-6
    np.testing.assert_allclose(float(into[1]), -1e-3 * np.hypot(10.0, 5.0) * 1e8, rtol=1e-6)


def test_droplet_thermodynamics():
    """Zeleznik's table obeys Gibbs-Duhem; a droplet at 298 K with 1.8 % humidity is about 75 wt% acid; drier or
    warmer air gives more concentrated acid and more H2SO4 gas."""
    from exochem.physics import aerosol as ae
    for t in (200.0, 250.0, 298.15, 350.0):
        x = 0.5 * (ae.X[:48] + ae.X[1:49])
        residual = x * np.diff(ae._MU_ACID[t][:49]) + (1 - x) * np.diff(ae._MU_WATER[t])
        assert np.abs(residual[5:]).max() < 2e-3             # the dilute end is too curved for this difference form
    np.testing.assert_allclose(ae.water_vapor_pressure(273.16), 611.657, rtol=1e-3)
    d = ae.Droplets([298.15, 298.15, 240.0], [1e3] * 3, 1e-7)
    humidity = np.array([0.018, 1e-4, 1e-4])
    saturation, per_particle, w = d.state(humidity * ae.water_vapor_pressure(d.T) / (KBOLTZMANN * d.T) * 1e-6)
    assert 0.73 < w[0] < 0.77 and w[1] > 0.82
    assert saturation[1] > 10 * saturation[0] and saturation[1] > 100 * saturation[2]
    assert np.all(per_particle > 1e6) and np.all(d.settling_velocity(9.8) > 0)


def test_sulfuric_acid_saturation_pressure():
    """The values of the EPACRIS expression for 75 wt% acid."""
    t = np.array([230.0, 288.0])
    n = sulfuric_acid_saturation(SimpleNamespace(tl=t))
    np.testing.assert_allclose(n * 1e6 * KBOLTZMANN * t, [1.38e-11, 9.18e-7], rtol=0.01)


def test_ammonia_saturation_pressure():
    """Near the measured triple point (195.4 K, 6.1 kPa) and normal boiling point (239.8 K, 101 kPa)."""
    t = np.array([195.4, 239.8, 500.0])
    n = ammonia_saturation(SimpleNamespace(tl=t))
    np.testing.assert_allclose(n[:2] * 1e6 * KBOLTZMANN * t[:2], [6.1e3, 1.013e5], rtol=0.1)
    assert np.isinf(n[2])


def test_sulfur_saturation_pressure():
    """S8 follows Lyons (2008): eq. 4 over the solid, the Table 1 fit over the liquid."""
    t = np.array([150.0, 298.15, 400.0, 700.0])
    pa = sulfur_saturation(SimpleNamespace(tl=t)) * 1e6 * KBOLTZMANN * t
    total = 101325.0 * 10.0 ** (8.7832 - 5166.0 / t[:2])          # all sulfur vapor over the solid
    assert np.all(pa[:2] < total) and np.all(pa[:2] > 0.4 * total)   # S8 is most of it, never more than all
    np.testing.assert_allclose(pa[2], 101325.0 * 10.0 ** (4.1879 - 3269.1 / 400.0), rtol=1e-12)
    assert np.isinf(pa[3])


@pytest.mark.parametrize("saturation", [0.0, 1.0, 40.0, 1e6, 1e30])
@pytest.mark.parametrize("particle", [0.0, 1e-3, 20.0, 1e8])
def test_nothing_condenses_without_gas(saturation, particle):
    """With no H2SO4 gas the droplets may evaporate but must never take gas up, at any density."""
    aer = jnp.array([saturation, 4e-6, 1e6, 5.0, 0.0])
    rate, d_gas, d_particle = droplet_exchange(0.0, particle, aer)
    assert float(rate) <= 1e-30
    assert np.isfinite([float(rate), float(d_gas), float(d_particle)]).all()


def test_condensation_coefficients_use_each_condensate():
    """k_c = m v / (2 rho d) with the condensate's own mass and density, relative to water."""
    from exochem.model import CONDENSATE, condensation_factor
    assert set(CONDENSATE) == {"NH3", "S8", "H2SO4", "NH4SH"}
    for name, (mass, density) in CONDENSATE.items():
        expected = (mass / density) / (18.0 / 1000.0) * np.sqrt(18.0 / mass)      # volume times speed
        assert np.isclose(condensation_factor(name), expected)
