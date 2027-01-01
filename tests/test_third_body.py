"""Third-body density from the composition: listed efficiencies and named colliders."""
from types import SimpleNamespace

import numpy as np
import pytest

from exochem.chemistry.assemble import ThermalReaction
from exochem.chemistry.mechanism import load_mechanism
from exochem.chemistry.network import build_network_assembled

# species numbers: 1 O, 2 O2, 3 O3, 4 N2, 5 H2
NUMBERS = {"O": 1, "O2": 2, "O3": 3, "N2": 4, "H2": 5}
MECHANISM = """
units: {length: cm, quantity: molec, activation-energy: K}
species:
- {name: O, composition: {O: 1}}
- {name: O2, composition: {O: 2}}
- {name: O3, composition: {O: 3}}
- {name: N2, composition: {N: 2}}
- {name: H2, composition: {H: 2}}
reactions:
- equation: O + O2 + M <=> O3 + M
  type: three-body
  rate-constant: {A: 1.0e-34, b: 0, Ea: 0}
  efficiencies: {N2: 2.0}
- equation: O + O2 (+N2) <=> O3 (+N2)
  type: falloff
  low-P-rate-constant: {A: 1.0e-34, b: 0, Ea: 0}
  high-P-rate-constant: {A: 1.0e-11, b: 0, Ea: 0}
"""


def network(tmp_path):
    path = tmp_path / "m.yaml"
    path.write_text(MECHANISM)
    reactions = [ThermalReaction("G", rx.index, (1, 2), (3,), rx,
                                 {NUMBERS[s]: v for s, v in rx.efficiencies.items()})
                 for rx in load_mechanism(path).reactions]
    asm = SimpleNamespace(reactions=reactions, thermo={}, names={v: k for k, v in NUMBERS.items()},
                          photolysis=[], photolysis_table=lambda: np.zeros((0, 8), int))
    total = np.array([1.0e18, 1.0e18])
    return build_network_assembled(asm, np.full(2, 300.0), np.full(2, 4.1e3), total, 5), total


def test_efficiencies_and_named_collider(tmp_path):
    net, total = network(tmp_path)
    x = np.zeros((2, 5))
    x[:, 3] = [1.0e18, 5.0e17]          # N2
    x[:, 4] = total - x[:, 3]           # H2
    net.update_third_bodies(x)
    # + M: every gas counts once, N2 twice
    np.testing.assert_allclose(net.kf[:, 0], 1.0e-34 * (total + x[:, 3]))
    # (+N2): N2 alone, in the Lindemann form
    low = 1.0e-34 * x[:, 3]
    np.testing.assert_allclose(net.kf[:, 1], low / (1.0 + low / 1.0e-11))


def test_scale_is_kept_and_missing_collider_warns(tmp_path):
    net, total = network(tmp_path)
    net.scale[:] = 0.1
    x = np.zeros((2, 5))
    x[:, 4] = total
    with pytest.warns(UserWarning, match="trace gas"):
        net.update_third_bodies(x)
    np.testing.assert_allclose(net.kf[:, 0], 0.1 * 1.0e-34 * total)
    assert np.all(net.kf[:, 1] < 1.0e-200)
