"""Self-contained unit tests."""
import jax.numpy as jnp
import numpy as np
import pytest

from exochem.config import Config
from exochem.simulate import next_step_factor
from exochem.solver import block_tridiagonal_solve


def test_block_tridiagonal_matches_dense():
    rng = np.random.default_rng(1)
    nl, nx = 7, 4
    D = rng.normal(size=(nl, nx, nx)) + 6 * np.eye(nx)
    L = rng.normal(size=(nl, nx, nx)) * 0.3
    U = rng.normal(size=(nl, nx, nx)) * 0.3
    b = rng.normal(size=(nl, nx))
    M = np.zeros((nl * nx, nl * nx))
    for k in range(nl):
        M[k * nx:(k + 1) * nx, k * nx:(k + 1) * nx] = D[k]
        if k > 0:
            M[k * nx:(k + 1) * nx, (k - 1) * nx:k * nx] = L[k]
        if k < nl - 1:
            M[k * nx:(k + 1) * nx, (k + 1) * nx:(k + 2) * nx] = U[k]
    expected = np.linalg.solve(M, b.ravel()).reshape(nl, nx)
    got = block_tridiagonal_solve(jnp.array(D), jnp.array(L), jnp.array(U), jnp.array(b))
    np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-10)


def test_step_size_control_matches_c_table():
    cases = {0.0005: 10.0, 0.002: 5.0, 0.005: 2.0, 0.02: 1.5, 0.04: 1.3, 0.08: 1.1,
             0.12: 1.0, 0.17: 0.9, 0.25: 0.7}
    for emax, fac in cases.items():
        assert next_step_factor(emax) == fac


def test_config_roundtrip(tmp_path):
    c = Config()
    c.planet.mass_kg = 1.23e25
    c.paths.out_dir = "x/"
    c.to_yaml(tmp_path / "c.yaml")
    c2 = Config.from_yaml(tmp_path / "c.yaml")
    assert c2.planet.mass_kg == 1.23e25 and c2.paths.out_dir == "x/"


def test_sensitivity_pressure_interpolation_weights():
    from exochem.sensitivity import locate
    pl = np.array([1e5, 1e4, 1e3, 1e2])             # bottom (high P) first, as in the model
    a, b, w = locate(pl, 1e4 * 0.999999)
    assert (a, b) == (1, 2) and 1 - w < 1e-5         # just below layer 1: almost all weight on it
    a, b, w = locate(pl, np.sqrt(1e3 * 1e2))
    assert (a, b) == (2, 3) and abs(w - 0.5) < 1e-12
    with pytest.raises(ValueError):
        locate(pl, 1e6)


def test_kzz_profile_file_replaces_uniform_value(tmp_path):
    from types import SimpleNamespace
    from exochem.config import Config
    from exochem.physics.atmosphere import kzz_at
    cfg = Config()
    cfg.paths.data_root = str(tmp_path)
    z = np.array([0.0, 50.0, 100.0])
    assert np.all(kzz_at(cfg, z) == 1e8)                         # uniform default
    (tmp_path / "kzz.dat").write_text("0 1e6\n100 1e8\n")
    cfg.transport.kzz_file = "kzz.dat"
    np.testing.assert_allclose(kzz_at(cfg, np.array([-10.0, 50.0, 200.0])), [1e6, 5.05e7, 1e8])   # clamped outside


def test_element_counts_from_species_names():
    from exochem.pathways import element_counts
    assert element_counts("CS2") == {"C": 1, "S": 2}
    assert element_counts("H2CS") == {"H": 2, "C": 1, "S": 1}
    assert element_counts("1CH2") == {"C": 1, "H": 2}          # leading digit = spin label
    assert element_counts("He") == {"He": 1}
    assert element_counts("HNO3") == {"H": 1, "N": 1, "O": 3}
