from pathlib import Path

import numpy as np
import pytest

from exochem.chemistry.mechanism import load_mechanism
from exochem.chemistry.species import SpeciesRegistry
from exochem.chemistry.thermo_io import continuity_report

DATA = Path(__file__).resolve().parents[1] / "reaction" / "manual"
NA, KB = 6.02214076e23, 1.380649e-23


@pytest.fixture(scope="module")
def mech():
    return load_mechanism(DATA / "manual.yaml")


def test_contents(mech):
    assert len(mech.reactions) == 325                    # numeric rows, in-house reactions, the other original and two S exchanges
    new = {"DMS", "CH3SCH2", "CS2", "H2CS", "HCS"}
    assert new | {"S3", "S4", "S8"} <= set(mech.species)
    assert "NS" not in mech.species                             # removed: too uncertain
    assert not any("CNO" in {*r.reactants, *r.products} for r in mech.reactions)   # left to the RMG file
    have = {n for n, s in mech.species.items() if s.thermo is not None}
    chlorine = {"Cl", "Cl2", "HCl", "HOCl", "ClO", "OClO"}   # NIST data with Wogan's chlorine set
    assert have == new | {"CS"} | chlorine                    # RMG-quality thermo only for the species RMG did not cover
    assert not continuity_report({n: mech.species[n].thermo for n in have}, tol=1e-3)


def test_sulfur_rates_match_photochem(mech):
    """S_n recombinations are Lindemann falloff and the two S exchanges bimolecular, as in Photochem 0.6.7."""
    T = np.array([300.0, 500.0, 735.0, 1500.0])
    P = np.array([1e3, 1e5, 1e6, 1e7])
    M = P / (KB * T) * 1e-6

    def rate(equation):
        rx = next(r for r in mech.reactions if r.equation == equation)
        return np.asarray(rx.forward(T, P, M), float)

    for equation, k0, kinf in (("S + S2 (+M) <=> S3 (+M)", 9.9e-26, 5e-11), ("S + S3 (+M) <=> S4 (+M)", 9e-26, 5e-11),
                               ("S2 + S2 (+M) <=> S4 (+M)", 9e-26, 3e-11), ("S4 + S4 (+M) <=> S8 (+M)", 9e-26, 1e-11)):
        low = k0 * T**-2.0 * M
        np.testing.assert_allclose(rate(equation), low / (1.0 + low / kinf), rtol=2e-5)
    np.testing.assert_allclose(rate("S + S3 <=> S2 + S2"), np.full(4, 4e-11), rtol=2e-5)
    np.testing.assert_allclose(rate("S + S4 <=> S2 + S3"), 4e-11 * np.exp(-500.0 / T), rtol=2e-5)


def test_every_species_has_an_adjacency_list(mech):
    reg = SpeciesRegistry.from_file(DATA / "manual_species.txt")
    assert set(reg.names()) == set(mech.species)


def test_arrhenius_rate_in_molecular_units(mech):
    r = next(x for x in mech.reactions if x.equation == "O + CS2 <=> CS + SO")
    T = np.array([1000.0])
    k = 3.54578e7 * 1e6 / NA * np.exp(-6824.104 / (8.314462 * 1000.0))        # cm3/molecule/s
    assert float(r.forward(T, np.array([1e5]), np.array([1e19]))[0]) == pytest.approx(k, rel=1e-6, abs=0)


def test_falloff_limits(mech):
    r = next(x for x in mech.reactions if x.equation == "H + CS (+M) <=> HCS (+M)")
    T = np.array([300.0]); P = np.array([1e5])
    k0 = 8.335e9 * T**-2.0 * 1e12 / NA**2                                       # cm6/molecule2/s
    kinf = 2.56452e7 * T**0.23 * np.exp(460.24 / (8.314462 * T)) * 1e6 / NA     # cm3/molecule/s
    low = float(r.forward(T, P, np.array([1e8]))[0])
    high = float(r.forward(T, P, np.array([1e30]))[0])
    assert low == pytest.approx(k0[0] * 1e8, rel=1e-3, abs=0)
    assert high == pytest.approx(kinf[0], rel=1e-3, abs=0)


def test_added_original_reactions_spot_checks(mech):
    """Three added original reactions of different forms against their formulas in the original C code."""
    import numpy as np
    T = np.array([300.0, 800.0, 1500.0, 2100.0])
    P = np.array([1e3, 1e5, 1e6, 1e7])
    M = P / (1.380649e-23 * T) * 1e-6

    def rate(equation):
        rx = next(r for r in mech.reactions[-204:] if r.equation == equation)
        return np.asarray(rx.forward(T, P, rx.default_efficiency * M), float)

    def jpl(lh, rh):                                   # LH M / (1 + LH M / RH) * 0.6^(1 / (1 + log10(LH M / RH)^2))
        pr = lh * M / rh
        return lh * M / (1.0 + pr) * 0.6 ** (1.0 / (1.0 + np.log10(pr) ** 2))

    # R 6: C + O2 -> CO + O
    np.testing.assert_allclose(rate("C + O2 <=> CO + O"), 5.1e-11 * (T / 298.0) ** -0.3, rtol=2e-5)
    # M 17: H + O2 (+M) -> HO2 (+M), termolecular falloff
    np.testing.assert_allclose(rate("H + O2 (+M) <=> HO2 (+M)"),
                               jpl(4.4e-32 * (T / 300.0) ** -1.3, 7.5e-11 * (T / 300.0) ** 0.2), rtol=2e-5)
    # T 4: N2O (+M) -> N2 + O, thermal dissociation falloff
    np.testing.assert_allclose(rate("N2O (+M) <=> N2 + O (+M)"),
                               jpl(5.88e-10 * np.exp(-28265.0 / T), 1.30e11 * np.exp(-30000.0 / T)), rtol=2e-5)
