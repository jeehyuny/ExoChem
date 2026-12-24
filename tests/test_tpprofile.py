import numpy as np
import pytest

from exochem.constants import AMU, GRAVITY, KBOLTZMANN
from exochem.tpprofile import hydrostatic_profile, read_table, write_tp


def test_isothermal_heights_match_the_exact_solution():
    mass, radius, temp, mu = 2.8547e25, 1.35893e7, 600.0, 2.5
    p = np.logspace(3, 8, 40)                                        # Pa, increasing
    z, lp, t = hydrostatic_profile(p, np.full_like(p, temp), np.full_like(p, mu), mass, radius,
                                   p_bottom=1e8, p_top=1e3, rows=51)
    # exact: 1/(R + z) = 1/R - kT ln(Pb/P) / (mu m_u G M)
    ratio = np.log(1e8 / 10.0 ** lp)
    exact = 1.0 / (1.0 / radius - KBOLTZMANN * temp * ratio / (mu * AMU * GRAVITY * mass)) - radius
    assert np.allclose(z * 1e3, exact, rtol=2e-4, atol=50.0)
    assert np.allclose(np.diff(z), np.diff(z)[0])                    # uniform height steps
    assert np.allclose(t, temp) and lp[0] == 8.0 and abs(lp[-1] - 3.0) < 1e-9


def test_outside_the_picaso_range_the_temperature_is_held(tmp_path):
    p = np.array([1e4, 1e6, 1e7])
    temp = np.array([300.0, 500.0, 900.0])
    z, lp, t = hydrostatic_profile(p, temp, np.full(3, 2.3), 5e25, 1.5e7, p_bottom=1e8, p_top=1e2, rows=21)
    assert t[0] == 900.0 and t[-1] == 300.0                          # held beyond both ends
    assert np.all(np.diff(t) <= 1e-9)                                # monotonic cooling upward here
    f = tmp_path / "tp.dat"
    write_tp(f, z, lp, t)
    back = np.loadtxt(f)
    assert back.shape == (21, 3) and np.allclose(back[:, 1], lp, atol=1e-6)


def test_read_table_by_header_or_position(tmp_path):
    f = tmp_path / "a.csv"                                           # header names, other order, extra column
    f.write_text("temperature,kz,mmw,pressure\n500,1,2.4,1.0\n400,1,2.3,0.1\n700,1,2.6,10\n")
    p, t, mu = read_table(f)
    assert list(p) == [0.1, 1.0, 10.0] and list(t) == [400.0, 500.0, 700.0] and list(mu) == [2.3, 2.4, 2.6]
    g = tmp_path / "b.csv"                                           # no header: pressure, temperature, mmw
    g.write_text("1,500,2.4\n0.1,400,2.3\n")
    assert list(read_table(g)[2]) == [2.3, 2.4]
    h = tmp_path / "c.csv"
    h.write_text("pressure,temperature\n1,500\n0.1,400\n")
    with pytest.raises(ValueError):
        read_table(h)


def test_source_picaso_makes_tp_dat_for_the_model(tmp_path):
    from exochem.config import Config
    from exochem.physics.atmosphere import build_atmosphere
    p = np.logspace(-6, 3, 50)
    (tmp_path / "mmw_profile.csv").write_text(
        "pressure,temperature,mmw\n" + "\n".join(f"{x},{400 + 30 * np.log10(x)},2.4" for x in p))
    cfg = Config()
    cfg.paths.out_dir = str(tmp_path)
    cfg.planet.mass_kg, cfg.planet.radius_m = 2.8547e25, 1.35893e7
    cfg.tp_profile.source = "picaso"
    cfg.tp_profile.picaso_file = "mmw_profile.csv"
    cfg.tp_profile.rows = 31
    atm = build_atmosphere(cfg)
    assert (tmp_path / "tp.dat").exists() and atm.nlayer == 30
    assert abs(atm.P[0] - 1e8) / 1e8 < 1e-6 and abs(atm.P[-1] - 0.1) / 0.1 < 1e-6    # the file's pressure range
    assert abs(atm.z[0]) < 1e-9                                                     # altitude 0 at the bottom
    cfg.tp_profile.source = "native"
    (tmp_path / "tp.dat").write_text("0 7 1000\n100 6 900\n")
    assert build_atmosphere(cfg).nlayer == 1                                         # native: the file is used as it is
    cfg.tp_profile.source = "other"
    with pytest.raises(ValueError):
        from exochem.tpprofile import ensure_tp
        ensure_tp(cfg)
