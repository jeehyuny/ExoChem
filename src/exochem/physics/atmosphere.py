"""Atmospheric structure and the transport coefficients derived from it.

Conventions (match the C code, translated to 0-based arrays):

* ``zbin`` layers.  Layer ``k`` (0-based) spans edges ``k`` and ``k+1``.
* Edge arrays (``z``, ``T``, ``P``, ``MMZ``) have ``zbin+1`` entries.
* Layer arrays (``zl``, ``tl``, ``pl``, ``MM``, ...) have ``zbin`` entries.
* ``KE[k]``, ``DM[k]``, ``dl[k]`` belong to the *upper edge* of layer ``k``
  (the C arrays ``KE[i]``, ``DM[i][j]`` with ``i = k+1``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import Config
from ..constants import AMU, GRAVITY, KBOLTZMANN, NAVOGADRO, PI, R_GAS
from ..io.tables import SpeciesTable, load_henry, load_tp


@dataclass
class Atmosphere:
    z: np.ndarray        # edge altitude [km]
    T: np.ndarray        # edge temperature [K]
    P: np.ndarray        # edge pressure [Pa]
    zl: np.ndarray
    tl: np.ndarray
    pl: np.ndarray
    MM: np.ndarray       # layer number density [cm-3]
    MMZ: np.ndarray      # edge number density [cm-3]
    thickl: float        # layer thickness [cm]
    gravity: float       # surface gravity [m/s2]

    @property
    def nlayer(self) -> int:
        return self.zl.size


def build_atmosphere(cfg: Config) -> Atmosphere:
    g = cfg.grid
    if cfg.tp_profile.source != "native":                  # tp_profile.source: picaso -> make tp.dat from the PICASO file
        from ..tpprofile import ensure_tp
        ensure_tp(cfg)
    h, logp, temp = load_tp(cfg.out_dir / "tp.dat")
    zmin, zmax = h[0], h[-1]
    zbin = g.zbin or h.size - 1                 # default: the tp.dat rows are the layer edges
    z = zmin + np.arange(zbin + 1) * (zmax - zmin) / zbin
    T = np.interp(z, h, temp)
    P = 10.0 ** np.interp(z, h, logp)          # tp.dat holds log10(P/Pa)
    zl = 0.5 * (z[1:] + z[:-1])
    tl = 0.5 * (T[1:] + T[:-1])
    pl = np.sqrt(P[1:] * P[:-1])
    ga = GRAVITY * cfg.planet.mass_kg / cfg.planet.radius_m**2
    return Atmosphere(
        z=z, T=T, P=P, zl=zl, tl=tl, pl=pl,
        MM=pl / KBOLTZMANN / tl * 1e-6,
        MMZ=P / KBOLTZMANN / T * 1e-6,
        thickl=(zmax - zmin) / zbin * 1e5,
        gravity=ga,
    )


# ---------------------------------------------------------------------------
# Eddy and molecular diffusion
# ---------------------------------------------------------------------------
def kzz_at(cfg: Config, z: np.ndarray) -> np.ndarray:
    """K_zz [cm2/s] at altitudes ``z`` [km]: the uniform ``transport.kzz`` or the profile in ``transport.kzz_file``."""
    t = cfg.transport
    if not t.kzz_file:
        return np.full(np.shape(z), t.kzz, float)
    a = np.loadtxt(cfg.path(t.kzz_file), ndmin=2)
    if a.shape[1] < 2 or np.any(np.diff(a[:, 0]) <= 0):
        raise ValueError(f"{t.kzz_file}: expected two columns (altitude [km], Kzz [cm2/s]) with increasing altitude")
    return np.interp(z, a[:, 0], a[:, 1])


def max_kzz(cfg: Config, atm: Atmosphere) -> float:
    return float(kzz_at(cfg, atm.z[1:]).max())


def eddy_diffusion(cfg: Config, atm: Atmosphere) -> np.ndarray:
    """K_zz at upper edges, converted to the solver unit [cm-3 s-1 per layer**2]."""
    return kzz_at(cfg, atm.z[1:]) / atm.thickl**2 * atm.MMZ[1:]


# H and H2 diffusion in a background gas: (coef_H, coef_H2, exp_H, exp_H2).
# The gas of each layer is split into three groups and the groups are combined with
# Blanc's law, 1/D = sum_g x_g / D_g.
_HH2_DIFFUSION = (
    (8.16, 4.08, 0.728, 0.728),   # H2-like: H2, He, H (Hu et al. 2012)
    (3.87, 2.15, 0.750, 0.750),   # CO2
    (4.37, 2.80, 0.698, 0.740),   # N2-like: everything else (N2, CO, H2O, CH4, ...)
)
_H2_LIKE, _CO2 = ("H2", "He", "H"), ("CO2",)


def bath_gas_fractions(n: np.ndarray, names) -> np.ndarray:
    """Number fractions ``(nlayer, 3)`` of the H2-like, CO2 and N2-like groups.

    ``n`` is ``(nlayer, nspecies)`` with ``names`` the species name of each column.
    """
    names = np.asarray(names)
    total = n.sum(axis=1)
    h2 = n[:, np.isin(names, _H2_LIKE)].sum(axis=1)
    co2 = n[:, np.isin(names, _CO2)].sum(axis=1)
    return np.stack([h2, co2, total - h2 - co2], axis=1) / total[:, None]


def mean_molecular_mass(n: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """Mean molecular mass [AMU] of the modelled gas; ``n`` is (nlayer, nspecies)."""
    return (n * mass).sum(axis=1) / n.sum(axis=1)


def molecular_diffusion(cfg: Config, atm: Atmosphere, names_X, mass_X, mmw, bath):
    """Return ``DM`` and ``dl`` with shape ``(nlayer, nx)``.

    ``DM`` is the molecular diffusion coefficient and ``dl`` the gravitational +
    thermal-diffusion (advective) coefficient, both in units of s-1, evaluated
    at the upper edge of each layer.
    """
    T = atm.T[1:, None]
    dT = (atm.T[1:] - atm.T[:-1])[:, None]
    mm = mmw[:, None]
    m = mass_X[None, :]
    thick = atm.thickl
    # Blanc's law over the bath-gas groups (``bath``: nlayer x 3 number fractions)
    inv_H = sum(bath[:, g:g + 1] / (c[0] * 1e17 * T**c[2]) for g, c in enumerate(_HH2_DIFFUSION))
    inv_H2 = sum(bath[:, g:g + 1] / (c[1] * 1e17 * T**c[3]) for g, c in enumerate(_HH2_DIFFUSION))
    D_H, D_H2 = 1.0 / inv_H / thick**2, 1.0 / inv_H2 / thick**2

    DM = 1.52e18 * np.sqrt(1.0 / m + 1.0 / mm) * np.sqrt(T) / thick**2
    alpha = np.full_like(DM, 0.25)                     # thermal diffusion factor
    isH, isH2 = (np.asarray(names_X) == "H")[None, :], (np.asarray(names_X) == "H2")[None, :]
    DM = np.where(isH, D_H, DM)
    DM = np.where(isH2, D_H2, DM)
    alpha = np.where(isH | isH2, 0.38, alpha)
    dl = DM / 2.0 * ((mm - m) * AMU * atm.gravity * thick * 1e-2 / KBOLTZMANN / T + alpha / T * dT)
    return DM, dl


def escape_velocity(cfg: Config, atm: Atmosphere, DM, std_X, names_X, mass_X, mmw, nsp):
    """Diffusion-limited escape frequency [s-1] per species column, for ``transport.escape`` only."""
    v = DM[-1] / atm.MMZ[-1] * atm.thickl * (mmw[-1] - mass_X) * AMU * atm.gravity * 1e-2 / KBOLTZMANN / atm.T[-1]
    wanted = [str(n) for n in cfg.transport.escape]
    unknown = sorted(set(wanted) - {str(n) for n in names_X})
    if unknown:
        raise ValueError(f"transport.escape: {', '.join(unknown)} is not a solved species")
    v = np.where(np.isin(np.asarray(names_X), wanted), np.maximum(v, 0.0), 0.0)
    vesc = np.zeros(nsp)
    vesc[std_X - 1] = v
    vesc[std_X[np.asarray(names_X) == "H2"] - 1] *= cfg.transport.mdiff_h2_f
    return vesc


def rainout_rates(cfg: Config, atm: Atmosphere, nsp: int) -> np.ndarray:
    """Wet-deposition rate per layer & species; multiply by n(H2O) for a true rate."""
    rf = cfg.transport.rain_factor
    if rf == 0.0:
        return np.zeros((atm.nlayer, nsp))
    H, HT = load_henry(cfg.path(cfg.paths.henry_file), nsp)
    tl = atm.tl[:, None]
    with np.errstate(divide="ignore"):
        heff = H[None, :] * np.exp(HT[None, :] * (1 / tl - 1 / 298.15))
        inv = np.where(heff > 0, 1.0 / (heff * 82.05746 * tl), np.inf)
    return 2e-6 / 55.0 / NAVOGADRO / (cfg.transport.cloud_density * 1e-9 + inv) * rf


def nh4sh_saturation(atm: Atmosphere):
    """Equilibrium product n(NH3) n(H2S) [cm-6] over solid NH4SH.

    log10(p_NH3 p_H2S / bar**2) = 14.82 - 4705 / T, after Lewis (1969), Icarus 10, 365.
    The coefficients were read from eq. 12 of arXiv:2509.04034, which prints "ln K" and no
    units; log10 and bar are used here because they put Jupiter's cloud base near 2 bar.
    Check against the original paper before relying on the exact numbers.
    """
    per_bar = 1e5 / KBOLTZMANN / atm.tl * 1e-6                  # cm-3 per bar
    return 10.0 ** (14.82 - 4705.0 / atm.tl) * per_bar**2


def _latent_heat_saturation(atm, mu, t_ref, p_ref, t_triple, t_critical, liquid, solid):
    """Saturation density [cm-3] from Clausius-Clapeyron with a latent heat L = a + b T [erg/g], integrated from
    p_ref [dyn/cm2] at t_ref in the liquid; (a, b) are given for the liquid and the solid."""
    tl = atm.tl
    gas = 8.314e7

    def integral(a, b, t1, t2):                       # of mu L / (R T^2) from t1 to t2
        return mu / gas * (a * (1.0 / t1 - 1.0 / t2) + b * np.log(t2 / t1))

    log_p = np.log(p_ref) + np.where(tl >= t_triple, integral(*liquid, t_ref, tl),
                                     integral(*liquid, t_ref, t_triple) + integral(*solid, t_triple, tl))
    n = np.exp(log_p) * 0.1 / KBOLTZMANN / tl * 1e-6
    return np.where(tl < t_critical, n, np.inf)


def ammonia_saturation(atm: Atmosphere):
    """NH3 saturation density [cm-3] (over ice below the triple point, 195.4 K, over liquid above; none above
    the critical point, 405.4 K).

    Clausius-Clapeyron integrated with a latent heat L = a + b T [erg/g] from 1.099006e7 dyn/cm2 at 300 K.
    The constants are those listed for NH3 in the Photochem data file zahnle_earth.yaml: a fit to Table 1.20 of
    Lodders & Fegley (1998), The Planetary Scientist's Companion, and to the NIST critical point.
    """
    return _latent_heat_saturation(atm, mu=17.031, t_ref=300.0, p_ref=1.099006e7, t_triple=195.4, t_critical=405.4,
                                   liquid=(1.622288e10, -8.552054e6), solid=(1.811218e10, 0.0))


# Lyons (2008), J. Sulfur Chem. 29, 269, Table 1: log10(p/atm) = a1 - a2/T, as (a1, a2)
_S_LIQUID = {2: (7.0240, 6091.2), 3: (6.3428, 6202.2), 4: (6.0028, 6047.5), 5: (5.1609, 4714.8),
             6: (4.8039, 3814.1), 7: (5.2127, 4113.6), 8: (4.1879, 3269.1)}     # each allotrope S_n over liquid
_S_ORTHORHOMBIC = (8.7832, 5166.0)     # all vapor over the solid, below 386 K
_S_MONOCLINIC = (8.4832, 5082.0)       # all vapor over the solid, 386-392 K


def sulfur_saturation(atm: Atmosphere):
    """S8 saturation density [cm-3] (over solid sulfur below 392 K, over liquid above; none above 675 K).

    Lyons (2008), J. Sulfur Chem. 29, 269, doi:10.1080/17415990802195615.  Over the liquid, the S8 fit of
    Table 1.  Over the solid, eq. 4: the total vapor over solid sulfur times the share of S8 in the sum of
    S2 to S8 over the (supercooled) liquid.  The upper limit, 675 K, is the assumption of the Photochem data.
    """
    tl = atm.tl
    log_liquid = {n: a1 - a2 / tl for n, (a1, a2) in _S_LIQUID.items()}
    share = 1.0 / sum(10.0 ** (value - log_liquid[8]) for value in log_liquid.values())     # of S8 in S2..S8
    a1, a2 = (np.where(tl < 386.0, o, m) for o, m in zip(_S_ORTHORHOMBIC, _S_MONOCLINIC))
    atmospheres = np.where(tl < 392.0, 10.0 ** (a1 - a2 / tl) * share, 10.0 ** log_liquid[8])
    n = atmospheres * 101325.0 / KBOLTZMANN / tl * 1e-6
    return np.where(tl < 675.0, n, np.inf)


def sulfuric_acid_saturation(atm: Atmosphere):
    """H2SO4 saturation density [cm-3] over a 75 wt% sulfuric acid solution.

    Vapor pressure of the pure acid from Ayers et al. (1980) as corrected by Kulmala & Laaksonen (1990), lowered by
    the chemical potential of H2SO4 in a 75 wt% solution (Giauque et al. 1960, measured at 25 C), in the form given
    by Seinfeld & Pandis (2006); ported from EPACRIS.  The acid concentration is fixed.  Used only when
    ``transport.h2so4_radius`` is 0; otherwise the droplets of :mod:`exochem.physics.aerosol` follow the humidity.
    """
    tl = atm.tl
    ln_atm = (-11.9521 + 10156.0 * (-1.0 / tl + 1.0 / 360.0 + 0.38 / 545.0 * (1.0 + np.log(360.0 / tl) - 360.0 / tl))
              - 3567.0 / (1.98726 * tl))
    return np.exp(ln_atm) * 101325.0 / KBOLTZMANN / tl * 1e-6


def water_saturation(atm: Atmosphere, reduction: float = 1.0):
    """H2O saturation density [cm-3] (saturation vapour pressure over liquid water above
    273.16 K, over ice below).

    Sources (checked 2026-12):
    * over ice: Murphy & Koop (2005), Q. J. R. Meteorol. Soc. 131, 1539, doi:10.1256/qj.04.94.
    * over liquid: Richards (1971), J. Phys. D 4, L15, doi:10.1088/0022-3727/4/4/101 (corrigendum 4, 876).
      The abstract prints the first coefficient as 13.3815, which is 2% off; 13.3185 is used here.
    """
    tl = atm.tl
    a = 1 - 373.15 / tl
    over_water = 101325 * np.exp(13.3185 * a - 1.9760 * a**2 - 0.6445 * a**3 - 0.1299 * a**4)
    over_ice = np.exp(9.550426 - 5723.265 / tl + 3.53068 * np.log(tl) - 0.00728332 * tl)
    ps = np.where(tl < 273.16, over_ice, over_water)
    return ps / KBOLTZMANN / tl * 1e-6 * reduction
