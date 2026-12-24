"""Write ``tp.dat`` from a temperature-pressure profile calculated by PICASO (or any T-P table).

``tp.dat`` holds three columns: height above the bottom of the model [km], log10 of the pressure [Pa] and the
temperature [K], on a grid of uniform height steps.  PICASO gives pressure and temperature but no heights, so the
heights are obtained here by integrating hydrostatic balance,

    dz = - k T / (mu m_u g(z)) dln P,      g(z) = G M / (R + z)^2,

with the planet mass and the radius at the bottom of the grid from the configuration and the mean molecular weight
mu of the PICASO chemistry.  Altitude 0 is the highest pressure of the file (or ``pressure_bottom_pa``).  Where the
model grid is wider than the PICASO profile, the temperature and mu of the nearest PICASO level are kept.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .constants import AMU, GRAVITY, KBOLTZMANN

_P_NAMES = ("pressure_bar", "pressure", "p_bar", "pressure[bar]")
_T_NAMES = ("temperature_k", "temperature", "t", "temperature[k]")
_MU_NAMES = ("mmw", "mu", "mean_molecular_weight")


def _column(header, names):
    low = [h.strip().lower() for h in header]
    for n in names:
        if n in low:
            return low.index(n)
    return None


def read_table(path):
    """Read the PICASO file: pressure [bar], temperature [K] and mean molecular weight [g/mol], one level per row.

    The columns are found by their header (pressure / temperature / mmw, as ``mmw_profile.csv`` from the PICASO
    notebook has them); a file without a header, or with other names, is read by position (first three columns).
    Returns arrays sorted by increasing pressure.
    """
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    try:
        float(rows[0][0])
        header, body = None, rows
    except ValueError:
        header, body = rows[0], rows[1:]
    data = np.array([[float(x) for x in r[:max(3, len(r))]] for r in body], dtype=float)
    if header is not None:
        cols = [_column(header, n) for n in (_P_NAMES, _T_NAMES, _MU_NAMES)]
        if None in cols:
            cols = [0, 1, 2]
    else:
        cols = [0, 1, 2]
    if data.shape[1] < 3:
        raise ValueError(f"{path}: need three columns: pressure [bar], temperature [K], mean molecular weight [g/mol]")
    p_bar, temp, mu = data[:, cols[0]], data[:, cols[1]], data[:, cols[2]]
    order = np.argsort(p_bar)
    p_bar, temp, mu = p_bar[order], temp[order], mu[order]
    if np.any(np.diff(p_bar) <= 0):
        raise ValueError(f"{path}: the pressures must be distinct")
    if np.any(p_bar <= 0) or np.any(temp <= 0) or np.any(mu <= 0):
        raise ValueError(f"{path}: pressure, temperature and mean molecular weight must be positive")
    return p_bar, temp, mu


def hydrostatic_profile(p_pa, temp, mu, mass_kg, radius_m, *, p_bottom, p_top, rows=101, steps=4000):
    """Heights and the tp.dat grid from a T-P(-mu) profile.

    ``p_pa``, ``temp``, ``mu`` are the profile (pressure increasing); ``p_bottom`` and ``p_top`` [Pa] bound the model.
    Returns ``(z_km, log10_p_pa, temp_k)``, each of length ``rows``, uniform in height.
    """
    if not p_bottom > p_top > 0:
        raise ValueError("pressure_bottom_pa must be larger than pressure_top_pa, both positive")
    lp_profile = np.log(p_pa)
    lp = np.linspace(np.log(p_bottom), np.log(p_top), steps + 1)             # bottom -> top (decreasing)
    t_fine = np.interp(lp, lp_profile, temp)                                   # np.interp keeps the end values: isothermal
    mu_fine = np.interp(lp, lp_profile, mu)
    gm = GRAVITY * mass_kg
    z = np.zeros(steps + 1)
    for i in range(steps):
        dlnp = lp[i + 1] - lp[i]                                               # < 0
        tm, mum = 0.5 * (t_fine[i] + t_fine[i + 1]), 0.5 * (mu_fine[i] + mu_fine[i + 1])
        zi = z[i]
        for _ in range(2):                                                     # midpoint gravity, one correction
            g = gm / (radius_m + zi) ** 2
            h = KBOLTZMANN * tm / (mum * AMU * g)
            dz = -h * dlnp
            zi = z[i] + 0.5 * dz
        z[i + 1] = z[i] + dz
    z_out = np.linspace(0.0, z[-1], rows)
    return z_out * 1e-3, np.interp(z_out, z, lp) / np.log(10.0), np.interp(z_out, z, t_fine)


def write_tp(path, z_km, log_p, temp):
    with open(path, "w") as f:
        for a, b, c in zip(z_km, log_p, temp):
            f.write(f"{a:.6f}\t{b:.6f}\t{c:.6f}\n")


def run_tp(cfg, *, picaso_file=None, p_bottom=None, p_top=None, rows=None, overwrite=False, backup=True, quiet=False):
    """Make ``<out_dir>/tp.dat`` from the PICASO file named in ``cfg.tp_profile`` (arguments override the YAML)."""
    t = cfg.tp_profile
    picaso_file = picaso_file or t.picaso_file
    if not picaso_file:
        raise SystemExit("tp_profile.picaso_file is empty: give the PICASO file (pressure [bar], temperature [K], "
                         "mean molecular weight [g/mol]) or use --picaso")
    path = Path(picaso_file).expanduser()
    if not path.is_absolute():
        path = cfg.out_dir / path if (cfg.out_dir / path).exists() else cfg.root / path
    p_bar, temp, mu = read_table(path)
    p_pa = p_bar * 1.0e5
    pb = p_bottom or t.pressure_bottom_pa or p_pa.max()            # altitude 0 at the highest pressure by default
    pt = p_top or t.pressure_top_pa or p_pa.min()
    nrows = rows or t.rows
    z, lp, tk = hydrostatic_profile(p_pa, temp, mu, cfg.planet.mass_kg, cfg.planet.radius_m,
                                    p_bottom=pb, p_top=pt, rows=nrows)
    out = cfg.out_dir / "tp.dat"
    if out.exists() and not overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it (the old file is kept as tp.dat.old)")
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    if out.exists() and backup:
        out.replace(cfg.out_dir / "tp.dat.old")
    write_tp(out, z, lp, tk)
    if not quiet:
        g = GRAVITY * cfg.planet.mass_kg / cfg.planet.radius_m ** 2
        print(f"[tp] {path.name}: {nrows} rows, {pb:.3g} Pa (altitude 0) to {pt:.3g} Pa, height {z[-1]:.0f} km; "
              f"T {tk[0]:.0f} K to {tk[-1]:.0f} K; g = {g:.2f} m/s2 ({g / 9.80665:.2f} g_earth) at the bottom; wrote {out}")
        if pb > p_pa.max() or pt < p_pa.min():
            print(f"[tp] note: the PICASO profile spans {p_pa.min():.3g}-{p_pa.max():.3g} Pa; outside it the temperature "
                  f"and mean molecular weight are held at the nearest level's value")
    return out


def ensure_tp(cfg):
    """Called whenever the atmosphere is built: with ``tp_profile.source: picaso`` (re)make tp.dat from the PICASO file."""
    source = cfg.tp_profile.source
    if source == "native":
        return
    if source != "picaso":
        raise ValueError(f"tp_profile.source must be 'native' or 'picaso', not {source!r}")
    run_tp(cfg, overwrite=True, backup=False, quiet=True)
