"""The assembled chemistry Jacobian against automatic differentiation of the source term."""
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from exochem.chemistry.kinetics import Kinetics, Layout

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
