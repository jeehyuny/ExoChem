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


def test_bimolecular_above_limit_fails_and_below_passes():
    lim = collision_limit([TRANSPORT["A"], TRANSPORT["B"]], 500.0)
    bad, s = check_collision_limits(_asm([_r(_rx(10 * lim), (1, 2), (3,))]), TRANSPORT, 500, 500, 1e5, 1e5)
    assert s["failed"] == 1 and bad[0].direction == "forward" and bad[0].ratio == pytest.approx(10, rel=1e-6)
    ok, s = check_collision_limits(_asm([_r(_rx(0.1 * lim), (1, 2), (3,))]), TRANSPORT, 500, 500, 1e5, 1e5)
    assert s["passed"] == 1 and not ok


def test_one_species_side_is_not_tested():
    """A -> B + C is tested only in the B + C direction; A -> B not at all."""
    asm = _asm([_r(_rx(1e30), (1,), (3,))])
    bad, s = check_collision_limits(asm, TRANSPORT, 500, 500, 1e5, 1e5)
    assert s["tested"] == 0 and not bad
    asm = _asm([_r(_rx(1e30), (1,), (2, 3))])
    bad, s = check_collision_limits(asm, TRANSPORT, 500, 500, 1e5, 1e5)
    assert s["tested"] == 1 and not bad          # forward skipped; reverse has no thermo here


def test_species_without_transport_are_skipped_and_named():
    asm = _asm([_r(_rx(1e30), (1, 2), (3,))])
    bad, s = check_collision_limits(asm, {"A": tr()}, 500, 500, 1e5, 1e5)
    assert not bad and s["tested"] == 0 and s["no_transport"] == ["B"]


def test_pressure_extremes_only_for_pressure_dependent_rates():
    seen = []
    def fwd(T, P, M):
        seen.append(P); return 0.0
    for kind, n in (("elementary", 1), ("falloff", 2)):
        seen.clear()
        rx = _rx(0.0, kind); rx.forward = fwd
        check_collision_limits(_asm([_r(rx, (1, 2), (3,))]), TRANSPORT, 500, 500, 1e3, 1e7)
        assert len(set(seen)) == n


def test_reverse_uses_thermo():
    # dG = 0 and dn = -1 -> Kc = c0^-1 ; the reverse k is kf*c0 and is compared with the C + ? limit (needs 2 products)
    g = SimpleNamespace(g_rt=lambda T: 0.0)
    asm = _asm([_r(_rx(1.0, reversible=True), (1, 2), (3, 1))])
    asm.thermo = {1: g, 2: g, 3: g}
    bad, s = check_collision_limits(asm, TRANSPORT, 500, 500, 1e5, 1e5)
    assert {v.direction for v in bad} == {"forward", "reverse"}


# ---- treatment of reactions above the limit ------------------------------------------------------------
from exochem.chemistry.collision import TREATED, UNCHANGED, UNRESOLVED, limit_rate  # noqa: E402


def test_limit_rate_is_parallel_when_only_low_t_is_above():
    lim = np.array([1.0, 1.1, 1.2])
    k, case = limit_rate(k=np.array([50.0, 8.0, 0.6]), k_lo=np.array([50.0] * 3), k_hi=np.array([0.6] * 3),
                         lim=lim, lim_lo=1.0, lim_hi=1.2)
    assert case == TREATED
    assert k == pytest.approx(lim * 0.6 / 1.2)                 # same shape as the limit, anchored at the high-T rate
    assert (k <= lim).all() and k[-1] == k.max()


def test_limit_rate_is_the_collision_rate_when_both_ends_are_above():
    k, case = limit_rate(k=np.array([5.0, 3.0]), k_lo=np.array([5.0, 5.0]), k_hi=np.array([3.0, 3.0]),
                         lim=np.array([1.0, 1.2]), lim_lo=1.0, lim_hi=1.2)
    assert case == TREATED and k == pytest.approx([1.0, 1.2])


def test_limit_rate_varies_smoothly_with_pressure():
    """The anchor is taken at each layer's own pressure, so no layer switches between rules."""
    lim = np.full(3, 1.0)
    k_hi = np.array([0.1, 0.5, 4.0])                            # rate at T_max grows with pressure
    k, case = limit_rate(k=np.array([9.0, 9.0, 9.0]), k_lo=np.array([9.0, 9.0, 9.0]), k_hi=k_hi,
                         lim=lim, lim_lo=1.0, lim_hi=1.0)
    assert case == TREATED and k == pytest.approx([0.1, 0.5, 1.0])


def test_limit_rate_leaves_other_cases_alone():
    k, case = limit_rate(k=np.array([0.1, 9.0]), k_lo=np.array([0.1, 0.1]), k_hi=np.array([9.0, 9.0]),
                         lim=np.array([1.0, 1.2]), lim_lo=1.0, lim_hi=1.2)
    assert case == UNRESOLVED and k == pytest.approx([0.1, 9.0])
    k, case = limit_rate(k=np.array([0.1, 0.2]), k_lo=np.array([0.1, 0.1]), k_hi=np.array([0.2, 0.2]),
                         lim=np.array([1.0, 1.2]), lim_lo=1.0, lim_hi=1.2)
    assert case == UNCHANGED and k == pytest.approx([0.1, 0.2])


def test_correction_keeps_detailed_balance():
    """Reverse above the limit at low T only -> reverse made parallel; forward follows from K."""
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
    kf, kr, logs = correct_reaction(asm, t, kf0, kr0, tl, pl, 1.0, TRANSPORT, 500.0, 2000.0)
    lim = collision_limit([TRANSPORT["B"], TRANSPORT["C"]], tl)
    assert (kr <= lim * (1 + 1e-12)).all()
    assert kf / kr == pytest.approx(1.0 / f)                      # kf/kr still equals Kc
    assert logs and all(l.direction == "reverse" and l.case == TREATED for l in logs)
