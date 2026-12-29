

def test_orbit_from_insolation_and_teq(tmp_path):
    import numpy as np
    from exochem.config import Config, S_EARTH, SIGMA_SB
    wl = np.linspace(100.0, 10000.0, 2000)
    spec = tmp_path / "star.txt"
    np.savetxt(spec, np.column_stack([wl, np.full_like(wl, 0.1)]))     # flat 0.1 W m-2 nm-1: 990 W m-2 at 1 AU
    base = {"planet": {"star_spectrum": str(spec)}}

    def cfg(**kw):
        return Config.from_dict({"planet": {**base["planet"], **kw}})

    f1 = 0.1 * (wl[-1] - wl[0])
    o = cfg(orbit_au=0.5).orbit_summary()
    assert abs(o["flux_w_m2"] - f1 / 0.25) < 1e-6 * f1
    s = cfg(insolation=2.0)
    assert abs(s.orbit_au - (f1 / (2 * S_EARTH)) ** 0.5) < 1e-12
    t = cfg(t_eq=800.0, albedo=0.3, heat_redistribution=0.5)
    flux = SIGMA_SB * 800.0**4 / (0.5 * 0.7)
    assert abs(t.orbit_summary()["flux_w_m2"] - flux) < 1e-6 * flux
    assert abs(t.orbit_summary()["t_eq"] - 800.0) < 1e-9
    assert abs(cfg().orbit_au - 1.0) < 1e-12                              # nothing given: 1 AU
    import pytest
    with pytest.raises(ValueError):
        cfg(orbit_au=0.1, insolation=1.0).orbit_summary()


def test_exponent_without_sign_is_a_number():
    """YAML reads 1.06e5 as text; numeric settings must still get a number."""
    import yaml

    from exochem.config import Config

    cfg = Config.from_dict(yaml.safe_load("sensitivity: {pressure_pa: 1.06e5, species: O2}"))
    assert cfg.sensitivity.pressure_pa == 1.06e5
    assert cfg.sensitivity.species == "O2"
