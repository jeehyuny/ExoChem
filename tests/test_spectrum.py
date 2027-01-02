import numpy as np
import pytest

from exochem.observation import read_observation
from exochem.spectrum import bin_spectrum, compare_with_observation, read_result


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


def _write(tmp_path, text):
    f = tmp_path / "obs.txt"
    f.write_text(text)
    return f


def test_read_observation_and_offset(tmp_path):
    f = _write(tmp_path, "wavelength,wavelength_error,rp^2,rp^2_error\n3.0,0.01,0.0064,0.0001\n2.9,0.01,0.0062,0.0001\n"
                         "3.1,0.01,0.0066,0.0\n")                  # the last row has a zero error and is dropped
    o = read_observation(f)
    assert list(o.wavelength) == [2.9, 3.0] and np.allclose(o.depth, [0.0062, 0.0064])
    assert "1 rows dropped" in o.summary and o.instruments == [""]
    model = np.array([0.0060, 0.0062])
    off, shifted, chi2, red = compare_with_observation(o.depth, o.error, model, True)
    assert np.allclose(off, 0.0002) and np.allclose(shifted, o.depth) and chi2 < 1e-9
    off0, _, chi20, red0 = compare_with_observation(o.depth, o.error, model, False)
    assert np.all(off0 == 0.0) and np.isclose(chi20, 2 * (0.0002 / 0.0001) ** 2) and np.isclose(red0, chi20 / 2)


def test_offset_weights_the_points_by_their_errors():
    obs, model = np.array([0.0062, 0.0070]), np.array([0.0060, 0.0060])      # differences 2e-4 and 1e-3
    err = np.array([1e-4, 3e-4])                                             # weights 9 : 1
    off, _, _, _ = compare_with_observation(obs, err, model, True)
    assert np.allclose(off, (9 * 2e-4 + 1e-3) / 10)


def test_every_instrument_gets_its_own_offset():
    obs = np.array([0.0062, 0.0064, 0.0070, 0.0072])
    model = np.array([0.0060, 0.0062, 0.0060, 0.0062])
    inst = np.array(["B", "B", "A", "A"])
    off, shifted, chi2, red = compare_with_observation(obs, np.full(4, 1e-4), model, True, inst)
    assert np.allclose(off, [2e-4, 2e-4, 1e-3, 1e-3]) and np.allclose(shifted, obs) and chi2 < 1e-9


def test_read_observation_needs_the_columns(tmp_path):
    with pytest.raises(SystemExit, match="depth or rp_rs"):
        read_observation(_write(tmp_path, "wavelength,wavelength_error,flux\n3.0,0.01,0.006\n"))
    with pytest.raises(SystemExit, match="wavelength bins"):
        read_observation(_write(tmp_path, "wavelength,wavemin,depth_ppm,depth_err_ppm\n3.0,2.9,6000,50\n"))


def test_missing_bin_widths_come_from_the_spacing_of_the_points(tmp_path):
    text = "wavelength,rp^2,rp^2_error\n" + "".join(f"{w},0.0064,0.0001\n" for w in (1.0, 1.1, 1.4, 1.5))
    o = read_observation(_write(tmp_path, text))
    assert np.allclose(o.half_width, [0.05, 0.05, 0.05, 0.05])      # half the smaller gap to a neighbor
    assert "no bin widths" in o.summary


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


def test_read_observation_in_ppm_with_bin_edges(tmp_path):
    head = "wave\twaveMin\twaveMax\tyval\tyerrLow\tyerrUpp\n"
    o = read_observation(_write(tmp_path, head + "3.0\t2.9\t3.1\t6400\t100\t120\n"))
    assert np.allclose([o.wavelength[0], o.half_width[0], o.depth[0], o.error[0]], [3.0, 0.1, 0.0064, 0.00011])
    with pytest.raises(SystemExit, match="not plausible"):     # fractions where ppm are expected
        read_observation(_write(tmp_path, head + "3.0\t2.9\t3.1\t0.0064\t0.0001\t0.0001\n"))


def test_units_and_widths_are_read_from_the_header(tmp_path):
    o = read_observation(_write(tmp_path, "# from a paper\nwave (nm)  full_width (nm)  depth (%)  err (%)  instrument\n"
                                          "3000 20 0.64 0.01 NIRSpec\n900 20 0.62 0.01 NIRISS\n"))
    assert np.allclose(o.wavelength, [0.9, 3.0]) and np.allclose(o.half_width, 0.01)
    assert np.allclose(o.depth, [0.0062, 0.0064]) and o.instruments == ["NIRISS", "NIRSpec"]


def test_header_in_a_comment_and_radius_ratio(tmp_path):
    o = read_observation(_write(tmp_path, "# wave,half_width,rp_rs,error\n3.0,0.01,0.08,0.001\n"))
    assert np.isclose(o.depth[0], 0.0064) and np.isclose(o.error[0], 2 * 0.08 * 0.001)


def test_unit_is_never_guessed_and_columns_can_be_named(tmp_path):
    f = _write(tmp_path, "lam,lmin,lmax,tdepth,sig\n3.0,2.9,3.1,0.29,0.01\n")
    names = {"bin_low": "lmin", "bin_high": "lmax", "depth": "tdepth", "error": "sig"}
    with pytest.raises(SystemExit, match="observation_units"):
        read_observation(f, names)
    assert np.isclose(read_observation(f, names, "percent").depth[0], 0.0029)
    with pytest.raises(SystemExit, match="no single column"):
        read_observation(f, {**names, "depth": "missing"}, "percent")


def test_haze_fit_recovers_the_parameters_despite_an_offset():
    from exochem._platon_worker import fit_haze

    wl = np.linspace(0.6, 5.0, 60)

    def model(factor, slope):
        return 0.003 + 2e-6 * np.log(1 + factor * wl ** -slope)

    err = np.full(wl.size, 1e-6)
    factor, slope = fit_haze(model, model(100.0, 2.0) + 3e-4, err, True)
    assert factor == pytest.approx(100.0, rel=0.02) and slope == pytest.approx(2.0, rel=0.02)
