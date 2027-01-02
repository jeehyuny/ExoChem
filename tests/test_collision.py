"""Collision-limit test: limit formula, species selection and the unimolecular exclusion."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from exochem.chemistry import collision as col
from exochem.chemistry.collision import Transport, check_collision_limits, collision_limit


def tr(sigma_a=3.0, eps_k=100.0, mass_amu=30.0):
    return Transport(sigma_a * 1e-10, eps_k * col.KB * col.NA, mass_amu * 1e-3)


def test_limit_has_gas_kinetic_size():
    k = collision_limit([tr(), tr()], 300.0)
    assert 1e-10 < k < 1e-9                      # a few 1e-10 cm3/s for ordinary molecules


def test_limit_scaling_at_high_t():
    """For T* >> 1 the collision integral is 1.16145 T*^-0.14874, so k ~ T^(1/2 - 0.14874)."""
    a, b = collision_limit([tr(eps_k=1.0)] * 2, 2000.0), collision_limit([tr(eps_k=1.0)] * 2, 8000.0)
    assert b / a == pytest.approx(4 ** (0.5 - 0.14874), rel=1e-3)


def _rx(k, kind="elementary", reversible=False):
    return SimpleNamespace(kind=kind, reversible=reversible, equation="A + B <=> C",
                           default_efficiency=1.0, forward=lambda T, P, M: k)


def _asm(reactions):
    return SimpleNamespace(names={1: "A", 2: "B", 3: "C"}, thermo={}, reactions=reactions)


def _r(rx, reactants, products):
    return SimpleNamespace(kind="G", index=1, reactants=reactants, products=products, rx=rx)


TRANSPORT = {"A": tr(), "B": tr(), "C": tr()}
AT = [(500.0, 1e5)]


def test_bimolecular_above_limit_fails_and_below_passes():
    lim = collision_limit([TRANSPORT["A"], TRANSPORT["B"]], 500.0)
    bad, s = check_collision_limits(_asm([_r(_rx(10 * lim), (1, 2), (3,))]), TRANSPORT, AT)
    assert s["failed"] == 1 and bad[0].direction == "forward" and bad[0].ratio == pytest.approx(10, rel=1e-6)
    ok, s = check_collision_limits(_asm([_r(_rx(0.1 * lim), (1, 2), (3,))]), TRANSPORT, AT)
    assert s["passed"] == 1 and not ok


def test_one_species_side_is_not_tested():
    """A -> B + C is tested only in the B + C direction; A -> B not at all."""
    asm = _asm([_r(_rx(1e30), (1,), (3,))])
    bad, s = check_collision_limits(asm, TRANSPORT, AT)
    assert s["tested"] == 0 and not bad
    asm = _asm([_r(_rx(1e30), (1,), (2, 3))])
    bad, s = check_collision_limits(asm, TRANSPORT, AT)
    assert s["tested"] == 1 and not bad          # forward skipped; reverse has no thermo here


def test_species_without_transport_are_skipped_and_named():
    asm = _asm([_r(_rx(1e30), (1, 2), (3,))])
    bad, s = check_collision_limits(asm, {"A": tr()}, AT)
    assert not bad and s["tested"] == 0 and s["no_transport"] == ["B"]


def test_rates_are_evaluated_only_at_the_given_points():
    seen = []

    def fwd(T, P, M):
        seen.append((T, P))
        return 0.0
    rx = _rx(0.0, "falloff")
    rx.forward = fwd
    check_collision_limits(_asm([_r(rx, (1, 2), (3,))]), TRANSPORT, [(200.0, 1e1), (700.0, 1e7)])
    assert seen == [(200.0, 1e1), (700.0, 1e7)]


def test_reverse_uses_thermo():
    # dG = 0 and dn = -1 -> Kc = c0^-1 ; the reverse k is kf*c0 and is compared with the C + ? limit (needs 2 products)
    g = SimpleNamespace(g_rt=lambda T: 0.0)
    asm = _asm([_r(_rx(1.0, reversible=True), (1, 2), (3, 1))])
    asm.thermo = {1: g, 2: g, 3: g}
    bad, s = check_collision_limits(asm, TRANSPORT, AT)
    assert {v.direction for v in bad} == {"forward", "reverse"}


# ---- treatment of reactions above the limit ------------------------------------------------------------
def test_only_the_layers_above_the_limit_are_capped():
    from exochem.chemistry.collision import correct_reaction

    tl, pl = np.array([300.0, 500.0, 700.0]), np.full(3, 1e5)
    lim = collision_limit([TRANSPORT["A"], TRANSPORT["B"]], tl)
    rx = _rx(0.0)                                                   # no pressure dependence
    t = SimpleNamespace(kind="G", index=1, reactants=(1, 2), products=(3,), rx=rx)
    kf0 = lim * np.array([10.0, 0.5, 2.0])
    kf, kr, logs = correct_reaction(_asm([]), t, kf0, np.zeros(3), tl, pl, TRANSPORT)
    assert kf == pytest.approx(lim * np.array([1.0, 0.5, 1.0]))
    assert (kr == 0).all() and logs[0].direction == "forward" and logs[0].layers == 2


def test_pressure_dependent_rate_is_frozen_below_1000_K():
    from exochem.chemistry.collision import T_FREEZE, correct_reaction

    tl, pl = np.array([300.0, 300.0, 1200.0]), np.array([1e1, 1e3, 1e3])
    lim = collision_limit([TRANSPORT["A"], TRANSPORT["B"]], tl)
    rx = _rx(0.0, "three-body")
    rx.has_third_body = True
    rx.forward = lambda T, P, M: 1e-30 * M * np.exp(-(np.asarray(T, float) - 1000.0) / 20.0)   # huge when cold
    t = SimpleNamespace(kind="G", index=1, reactants=(1, 2), products=(3,), rx=rx)

    def at(T):
        return rx.forward(T, pl, pl / (col.K_BOLTZMANN * T) * 1e-6)
    kf0 = at(tl)
    assert (kf0[:2] > lim[:2]).all()
    kf, _, logs = correct_reaction(_asm([]), t, kf0, np.zeros(3), tl, pl, TRANSPORT)
    assert logs[0].pdep and logs[0].layers == 2
    assert kf[:2] == pytest.approx(at(np.full(3, T_FREEZE))[:2])     # value at 1000 K, local pressure
    assert kf[1] / kf[0] == pytest.approx(1e2)                       # still proportional to pressure
    assert kf[2] == pytest.approx(kf0[2])                            # hot layer: as written

    rx.forward = lambda T, P, M: 1e-40 * M                           # never above the limit: untouched
    kf0 = at(tl)
    kf, _, logs = correct_reaction(_asm([]), t, kf0, np.zeros(3), tl, pl, TRANSPORT)
    assert not logs and kf == pytest.approx(kf0)


def test_freezing_never_raises_a_rate():
    """A rate that grows with temperature keeps its small cold value although it is over the limit when hot."""
    from exochem.chemistry.collision import correct_reaction

    tl, pl = np.array([300.0, 1500.0]), np.full(2, 1e5)
    lim = collision_limit([TRANSPORT["A"], TRANSPORT["B"]], tl)
    rx = _rx(0.0, "falloff")
    rx.has_third_body = False
    rx.forward = lambda T, P, M: 1e-3 * np.exp(-1e4 / np.asarray(T, float))
    t = SimpleNamespace(kind="G", index=1, reactants=(1, 2), products=(3,), rx=rx)
    kf0 = rx.forward(tl, pl, None)
    kf, _, logs = correct_reaction(_asm([]), t, kf0, np.zeros(2), tl, pl, TRANSPORT)
    assert kf[0] == pytest.approx(kf0[0]) and kf[1] == pytest.approx(lim[1]) and logs[0].layers == 1


def test_correction_keeps_detailed_balance():
    """Reverse above the limit at low T only -> capped there; forward follows from K."""
    from exochem.chemistry.collision import correct_reaction

    tl = np.array([500.0, 1000.0, 1500.0, 2000.0])
    pl = np.full(4, 1e5)
    g = SimpleNamespace(g_rt=lambda T: np.zeros_like(np.asarray(T, float)))
    rx = _rx(1.0, reversible=True)
    rx.forward = lambda T, P, M: 1e12 * (500.0 / np.asarray(T, float)) ** 6     # falls steeply with T
    rx.has_third_body = False
    asm = SimpleNamespace(names={1: "A", 2: "B", 3: "C"}, thermo={1: g, 2: g, 3: g}, reactions=[])
    t = SimpleNamespace(kind="G", index=1, reactants=(1,), products=(2, 3), rx=rx)   # A -> B + C
    f = np.exp(-np.log(1e5 / (col.K_BOLTZMANN * tl) * 1e-6))                 # kr / kf for dn = +1, dG = 0
    kf0 = 1e12 * (500.0 / tl) ** 6
    kr0 = kf0 * f
    assert collision_limit([TRANSPORT["B"], TRANSPORT["C"]], 500.0) < kr0[0]   # really above the limit at 500 K
    kf, kr, logs = correct_reaction(asm, t, kf0, kr0, tl, pl, TRANSPORT)
    lim = collision_limit([TRANSPORT["B"], TRANSPORT["C"]], tl)
    assert (kr <= lim * (1 + 1e-12)).all()
    assert kf / kr == pytest.approx(1.0 / f)                      # kf/kr still equals Kc
    assert logs and all(l.direction == "reverse" for l in logs)
