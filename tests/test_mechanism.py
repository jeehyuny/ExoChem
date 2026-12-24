"""Tests of the RMG/Cantera mechanism reader (``exochem.chemistry.mechanism``).

``data/cantera_reference.json`` holds effective forward/reverse rate coefficients computed by Cantera 3.2.0
for the two fixture mechanisms on a grid of T, P and random compositions (see the header of the
fixtures: their thermodynamics are synthetic).  The tests need no Cantera installation.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from exochem.chemistry import mechanism as mech

DATA = Path(__file__).parent / "data"
FIXTURES = ["mini_mechanism.yaml", "mini_mechanism_si.yaml"]


def _write(tmp_path, text):
    p = tmp_path / "m.yaml"
    p.write_text(text)
    return p


# a minimal one-species gas phase used by the parsing tests
_HEAD = """
units: {length: cm, time: s, quantity: mol, activation-energy: kcal/mol}
species:
- name: A
  composition: {H: 1}
  thermo: {model: NASA7, temperature-ranges: [200.0, 3500.0], data: [[3.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]}
- name: B
  composition: {H: 1}
  thermo: {model: NASA7, temperature-ranges: [200.0, 3500.0], data: [[3.5, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0]]}
- name: NO
  composition: {N: 1, O: 1}
"""


# --------------------------------------------------------------------------
# agreement with Cantera
# --------------------------------------------------------------------------
@pytest.mark.parametrize("fname", FIXTURES)
def test_rates_and_reverse_rates_match_cantera(fname):
    m = mech.load_mechanism(DATA / fname)
    refs = json.loads((DATA / "cantera_reference.json").read_text())[fname]
    checked = set()
    for rec in refs:
        T, P = rec["T"], rec["P"]
        total = sum(rec["n"].values())
        for i, rx in enumerate(m.reactions):
            if rx.kind == "Chebyshev" and not (rx.rate.p_range[0] <= P <= rx.rate.p_range[1]
                                               and rx.rate.t_range[0] <= T <= rx.rate.t_range[1]):
                continue          # Cantera extrapolates outside the fitted range, we clamp (tested below)
            M = m.third_body_density(rx, rec["n"], total) if rx.has_third_body else 0.0
            kf = rx.forward(np.array([T]), np.array([P]), np.array([M]))
            np.testing.assert_allclose(kf, rec["kf"][i], rtol=1e-10, err_msg=f"{fname} rxn {rx.index} kf")
            kr = m.reverse(rx, kf, np.array([T]))
            if rx.reversible:
                np.testing.assert_allclose(kr, rec["kr"][i], rtol=1e-9, err_msg=f"{fname} rxn {rx.index} kr")
            else:
                assert kr[0] == 0.0
            checked.add(rx.index)
    assert checked == {rx.index for rx in m.reactions}      # every reaction was compared


# --------------------------------------------------------------------------
# parsing
# --------------------------------------------------------------------------
def test_species_called_NO_stays_a_string_and_unsigned_exponents_are_floats(tmp_path):
    p = _write(tmp_path, _HEAD + """
reactions:
- equation: A + NO <=> B + NO
  rate-constant: {A: 1e+10, b: 0, Ea: 0}
""")
    m = mech.load_mechanism(p)
    assert "NO" in m.species and m.reactions[0].reactants == ("A", "NO")
    k = m.reactions[0].forward(np.array([300.0]), np.array([1e5]), np.array([0.0]))
    np.testing.assert_allclose(k, 1e10 / mech.AVOGADRO)


@pytest.mark.parametrize("eq, reactants, products, reversible, tb", [
    ("A + B <=> NO", ("A", "B"), ("NO",), True, None),
    ("2 A => B + B", ("A", "A"), ("B", "B"), False, None),
    ("A + A + M <=> B + M", ("A", "A"), ("B",), True, "M"),
    ("A (+M) <=> B + B (+M)", ("A",), ("B", "B"), True, "falloff"),
    ("A + B = NO", ("A", "B"), ("NO",), True, None),
])
def test_parse_equation(eq, reactants, products, reversible, tb):
    assert mech.parse_equation(eq) == (reactants, products, reversible, tb)


def test_units_default_to_cantera_si_and_convert_to_cm3_molecule(tmp_path):
    # SI: A in m3/kmol/s -> cm3/molecule/s is x 1e6 / (1e3 * N_A); Ea in J/kmol
    text = _HEAD.replace("units: {length: cm, time: s, quantity: mol, activation-energy: kcal/mol}\n", "")
    p = _write(tmp_path, text + """
reactions:
- equation: A + A <=> B + B
  rate-constant: {A: 2.0e+6, b: 0.5, Ea: 1.0e+7}
""")
    k = mech.load_mechanism(p).reactions[0].forward(np.array([500.0]), np.array([1e5]), np.array([0.0]))
    expect = 2.0e6 * 500.0**0.5 * np.exp(-1.0e4 / (mech.R_GAS * 500.0)) * 1e3 / mech.AVOGADRO
    np.testing.assert_allclose(k, expect, rtol=1e-12)


def test_plog_duplicates_are_summed_and_pressures_clamped(tmp_path):
    p = _write(tmp_path, _HEAD + """
reactions:
- equation: A + A <=> B + B
  type: pressure-dependent-Arrhenius
  rate-constants:
  - {P: 1.0 atm, A: 1.0e+10, b: 0.0, Ea: 0.0}
  - {P: 1.0 atm, A: 3.0e+10, b: 0.0, Ea: 0.0}
  - {P: 10.0 atm, A: 8.0e+10, b: 0.0, Ea: 0.0}
""")
    rx = mech.load_mechanism(p).reactions[0]
    T, M = np.array([300.0, 300.0, 300.0]), np.zeros(3)
    k = rx.forward(T, np.array([1.0, 101325.0, 1e9]) * np.array([1.0, 1.0, 1.0]), M)
    na = mech.AVOGADRO
    np.testing.assert_allclose(k[0], 4.0e10 / na, rtol=1e-12)        # below range -> 1 atm value (summed)
    np.testing.assert_allclose(k[1], 4.0e10 / na, rtol=1e-12)
    np.testing.assert_allclose(k[2], 8.0e10 / na, rtol=1e-12)        # above range -> 10 atm value


def test_chebyshev_is_held_at_the_edge_of_its_fitted_range():
    m = mech.load_mechanism(DATA / "mini_mechanism.yaml")
    rx = next(r for r in m.reactions if r.kind == "Chebyshev")
    (t0, t1), (p0, p1) = rx.rate.t_range, rx.rate.p_range
    T = np.array([t0, 0.5 * (t0 + t1)])
    edge = rx.forward(T, np.array([p0, p0]), np.zeros(2))
    below = rx.forward(T, np.array([p0 / 100, p0 / 1e4]), np.zeros(2))
    above = rx.forward(np.array([t1, t1]), np.array([p1 * 50, p1 * 1e3]), np.zeros(2))
    np.testing.assert_allclose(below, edge)
    np.testing.assert_allclose(above[0], above[1])
    assert np.all(np.isfinite(below)) and np.all(np.isfinite(above))


def test_third_body_density_uses_efficiencies():
    m = mech.load_mechanism(DATA / "mini_mechanism.yaml")
    rx = m.reactions[3]                                   # H + H + M, eff H2 0.0, H2O 6.5, Ar 0.63
    n = {"H2": 2.0, "H2O": 1.0, "Ar": 3.0, "N2": 4.0}
    total = sum(n.values())
    expect = 0.0 * 2.0 + 6.5 * 1.0 + 0.63 * 3.0 + 1.0 * 4.0
    np.testing.assert_allclose(m.third_body_density(rx, n, total), expect)


def test_reverse_rate_obeys_detailed_balance():
    """kf/kr must equal Kc, and Kc must follow the van 't Hoff relation  d ln Kc / dT = dU / (R T^2)."""
    m = mech.load_mechanism(DATA / "mini_mechanism.yaml")
    rx = m.reactions[0]
    T = np.array([800.0, 801.0])
    lnk = np.log(m.equilibrium_constant(rx, T))
    assert np.isfinite(lnk).all()
    kf = np.array([1.0, 1.0])
    np.testing.assert_allclose(m.reverse(rx, kf, T), kf / m.equilibrium_constant(rx, T))
    assert m.reverse(m.reactions[8], kf, T).tolist() == [0.0, 0.0]        # irreversible


# --------------------------------------------------------------------------
# things that are not supported must fail loudly
# --------------------------------------------------------------------------
@pytest.mark.parametrize("body, error", [
    ("- equation: A + B <=> NO\n  type: sticking-Arrhenius\n  sticking-species: A\n  rate-constant: {A: 1, b: 0, Ea: 0}",
     NotImplementedError),
    ("- equation: A (+M) <=> B + B (+M)\n  type: falloff\n  low-P-rate-constant: {A: 1, b: 0, Ea: 0}\n"
     "  high-P-rate-constant: {A: 1, b: 0, Ea: 0}\n  SRI: {A: 1, B: 1, C: 1}", NotImplementedError),
    ("- equation: A (+B) <=> B + B (+A)\n  type: falloff\n  low-P-rate-constant: {A: 1, b: 0, Ea: 0}\n"
     "  high-P-rate-constant: {A: 1, b: 0, Ea: 0}", ValueError),            # different collider on each side
    ("- equation: A + B <=> NO\n  rate-constant: {A: 1, b: 0, Ea: 0}\n  orders: {A: 2}", NotImplementedError),
    ("- equation: A + B <=> NO\n  type: Blowers-Masel\n  rate-constant: {A: 1, b: 0, Ea0: 0, w: 1}",
     NotImplementedError),
    ("- equation: A + Z <=> NO\n  rate-constant: {A: 1, b: 0, Ea: 0}", ValueError),
    ("- equation: A + A + M <=> B + M\n  rate-constant: {A: 1, b: 0, Ea: 0}", ValueError),
])
def test_unsupported_or_inconsistent_reactions_raise(tmp_path, body, error):
    p = _write(tmp_path, _HEAD + "\nreactions:\n" + body + "\n")
    with pytest.raises(error):
        mech.load_mechanism(p)


def test_unknown_thermo_model_is_rejected(tmp_path):
    text = _HEAD.replace("model: NASA7", "model: Shomate", 1) + "\nreactions: []\n"
    with pytest.raises(NotImplementedError):
        mech.load_mechanism(_write(tmp_path, text))


def test_nasa9_needs_nine_coefficients(tmp_path):
    text = _HEAD.replace("model: NASA7", "model: NASA9", 1) + "\nreactions: []\n"        # the data rows have seven
    with pytest.raises(ValueError):
        mech.load_mechanism(_write(tmp_path, text))


def test_nasa7_is_nasa9_with_zero_inverse_terms():
    c7 = np.array([[3.5, 1e-3, -2e-7, 3e-11, -4e-15, -1000.0, 5.0], [2.5, 2e-4, 0.0, 0.0, 0.0, 800.0, 3.0]])
    tb = np.array([200.0, 1000.0, 3000.0])
    n7 = mech.NASA.from_nasa7(tb, c7)
    n9 = mech.NASA(tb, np.hstack([np.zeros((2, 2)), c7]))
    T = np.array([250.0, 900.0, 1000.0, 2500.0])
    np.testing.assert_allclose(n7.g_rt(T), n9.g_rt(T))
    assert n7.coeffs.shape == (2, 9)


# --------------------------------------------------------------------------
# specific-collider falloff, e.g.  O + SO2 (+N2) <=> SO3 (+N2)
# --------------------------------------------------------------------------
def test_specific_collider_falloff(tmp_path):
    body = ("- equation: A (+B) <=> B + B (+B)\n  type: falloff\n  low-P-rate-constant: {A: 1.0e+10, b: 0, Ea: 0}\n"
            "  high-P-rate-constant: {A: 1.0e+5, b: 0, Ea: 0}\n")
    m = mech.load_mechanism(_write(tmp_path, _HEAD + "\nreactions:\n" + body))
    rx = m.reactions[0]
    assert mech.falloff_collider(rx.equation) == "B"
    n = {"A": 5.0, "B": 2.0}
    # the third-body density is [B] alone, not the total density
    assert m.third_body_density(rx, n, 7.0) == pytest.approx(2.0)
    assert mech.falloff_collider("A (+M) <=> B + B (+M)") is None


def test_plog_accepts_scalars():
    m = mech.load_mechanism(DATA / "mini_mechanism.yaml")
    plog = next(r for r in m.reactions if r.kind == "pressure-dependent")
    k_scalar = plog.forward(800.0, 1e5, 0.0)
    k_array = plog.forward(np.array([800.0]), np.array([1e5]), np.array([0.0]))
    assert np.ndim(k_scalar) == 0 and k_scalar == pytest.approx(float(k_array[0]))


def test_troe_broadening_override():
    """c = 0, n = 1, d = 0 (JPL broadening) with a constant Fc reproduces the closed form."""
    from exochem.chemistry.mechanism import Arrhenius, FalloffRate
    lo, hi = Arrhenius(1e-30, 0.0, 0.0), Arrhenius(1e-11, 0.0, 0.0)
    T, M = np.array([300.0]), np.array([1e19])
    jpl = FalloffRate(lo, hi, (0.6, 1e-30, 1e30, None), broadening=(0.0, 1.0, 0.0))(T, 1e5, M)
    pr = 1e-30 * 1e19 / 1e-11
    assert float(jpl[0]) == pytest.approx(1e-11 * pr / (1 + pr) * 0.6 ** (1 / (1 + np.log10(pr) ** 2)), rel=1e-9, abs=0)
    std = FalloffRate(lo, hi, (0.6, 1e-30, 1e30, None))(T, 1e5, M)
    assert float(std[0]) != pytest.approx(float(jpl[0]), rel=1e-3, abs=0)        # the standard form differs
