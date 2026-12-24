import numpy as np
import pytest

from exochem.spectrum import bin_spectrum, radius_at_pressure, read_result


def test_radius_at_one_bar_adds_the_altitude():
    p = np.array([4e7, 1e6, 1e5, 1e3, 1.0])
    z = np.array([0.0, 800.0, 1500.0, 3000.0, 6000.0])
    assert radius_at_pressure(6.0e7, z, p, 1e5) == pytest.approx(6.0e7 + 1.5e6)
    mid = radius_at_pressure(6.0e7, z, p, 1e4)                      # between 1e5 and 1e3 Pa: log interpolation
    assert 6.0e7 + 1.5e6 < mid < 6.0e7 + 3.0e6
    with pytest.raises(ValueError):
        radius_at_pressure(6.0e7, z, p, 1e9)


def test_bins_have_the_requested_resolving_power():
    wl = np.geomspace(0.5, 10.0, 5000)
    x, y = bin_spectrum(wl, np.ones_like(wl), 100.0)
    assert np.allclose(y, 1.0)
    assert np.median(x[1:] / x[:-1]) == pytest.approx(1 + 1 / 100.0, rel=0.05)


def test_result_is_read_as_mixing_ratios(tmp_path):
    f = tmp_path / "Concentration.dat"
    f.write_text("z\t\tz0\t\tz1\t\tT\t\tP\t\tH2\t\tHe\t\t\nkm\t\tkm\t\tkm\t\tK\t\tPa\t\t\n"
                 "0.5\t0\t1\t1000\t1e5\t9e18\t1e18\t\n1.5\t1\t2\t900\t1e4\t9e17\t1e17\t\n")
    r = read_result(f)
    assert r["names"] == ["H2", "He"]
    assert np.allclose(r["mixing_ratio"], [[0.9, 0.1], [0.9, 0.1]])
    assert np.allclose(r["pressure"], [1e5, 1e4])


def test_read_observation_and_offset(tmp_path):
    from exochem.spectrum import compare_with_observation, read_observation

    f = tmp_path / "obs.csv"
    f.write_text("wavelength,wavelength_error,rp^2,rp^2_error\n3.0,0.01,0.0064,0.0001\n2.9,0.01,0.0062,0.0001\n"
                 "3.1,0.01,0.0066,0.0\n")                       # the last row has a zero error and is dropped
    wl, hw, depth, err = read_observation(f)
    assert list(wl) == [2.9, 3.0] and np.allclose(depth, [0.0062, 0.0064])
    model = np.array([0.0060, 0.0062])
    off, shifted, chi2, red = compare_with_observation(wl, hw, depth, err, model, True)
    assert np.isclose(off, 0.0002) and np.allclose(shifted, depth) and chi2 < 1e-9
    off0, _, chi20, red0 = compare_with_observation(wl, hw, depth, err, model, False)
    assert off0 == 0.0 and np.isclose(chi20, 2 * (0.0002 / 0.0001) ** 2) and np.isclose(red0, chi20 / 2)


def test_read_observation_needs_the_columns(tmp_path):
    from exochem.spectrum import read_observation

    f = tmp_path / "bad.csv"
    f.write_text("wavelength,depth\n3.0,0.006\n")
    with pytest.raises(SystemExit):
        read_observation(f)


def test_platon_names_follow_the_structure_not_the_label():
    from exochem.chemistry.species import Adjacency
    from exochem.spectrum import platon_names

    text = {
        "SCO": "1 S u0 p2 c0 {3,D}\n2 O u0 p2 c0 {3,D}\n3 C u0 p0 c0 {1,D} {2,D}",
        "resonance_SO2": "1 S u0 p1 c+1 {2,S} {3,D}\n2 O u0 p3 c-1 {1,S}\n3 O u0 p2 c0 {1,D}",
        "HNC": "1 N u0 p0 c+1 {2,T} {3,S}\n2 C u0 p1 c-1 {1,T}\n3 H u0 p0 c0 {1,S}",
        "HCN": "1 N u0 p0 c+1 {2,T} {3,S}\n2 C u0 p1 c-1 {1,T}\n3 H u0 p0 c0 {1,S}",    # mislabelled HNC
        "O(9)": "multiplicity 3\n1 O u2 p2 c0",
        "O1D": "multiplicity 1\n1 O u0 p3 c0",
        "C2H2": "1 C u0 p0 c0 {2,T} {3,S}\n2 C u0 p0 c0 {1,T} {4,S}\n3 H u0 p0 c0 {1,S}\n4 H u0 p0 c0 {2,S}",
    }
    structures = {name: Adjacency.parse(t) for name, t in text.items()}
    names = list(text) + ["gone"]
    assert platon_names(names, structures) == ["OCS", "SO2", "", "", "O", "", "C2H2", "?"]


def test_worker_uses_the_label_only_where_the_structure_cannot_decide():
    from exochem._platon_worker import platon_key

    molecules, known = {"HCN", "OCS"}, ["HCN", "OCS", "Added"]
    assert platon_key("COS", "OCS", molecules, known) == "OCS"
    assert platon_key("HCN", "", molecules, known) == ""           # a different molecule with PLATON's label
    assert platon_key("HCN", "?", molecules, known) == "HCN"       # structure unknown: by name
    assert platon_key("Added", "", molecules, known) == "Added"    # opacity added by the user, not in the table
    assert platon_key("S", "S", molecules, known) == ""            # identified, but PLATON has no opacity
