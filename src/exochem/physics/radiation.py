"""UV-visible radiative transfer and photolysis rates.

Direct beam: Beer-Lambert.  Diffuse light: delta-Eddington two-stream solved on a
re-gridded optical-depth axis (layers of at most ``tau_threshold``), exactly as
in the C code.  Everything is vectorised across wavelengths with JAX; the
per-wavelength layer count is handled by padding to the maximum
``ceil(tau_max / tau_threshold)`` sublayers (padded rows are decoupled
identity equations).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ..config import Config
from ..constants import CLIGHT, HPLANCK, KBOLTZMANN, PI
from ..io.tables import SpeciesTable
from .atmosphere import Atmosphere

# molecular opacities that are not tied to a photolysis channel: opacity file stem -> species name
OPACITY_GASES = {
    "CO2": "CO2", "O2": "O2", "H2O": "H2O", "OH": "OH", "H2CO": "CH2O", "H2O2": "H2O2", "HO2": "HO2", "CO": "CO",
    "O3": "O3", "CH4": "CH4", "C2H2": "C2H2", "C2H4": "C2H4", "C2H6": "C2H6", "CH2O2": "HOCHO", "HCN": "HCN",
    "NH3": "NH3", "N2O": "N2O", "NO": "NO", "NO2": "NO2", "HNO3": "HNO3", "H2S": "H2S", "SO2": "SO2", "OCS": "COS",
}
# Rayleigh scatterers: species name -> refractive-index formula of rayleigh_cross_section
RAYLEIGH_GASES = {"H2": 6, "He": 2, "N2": 3, "CO2": 1, "CH4": 5, "NH3": 4, "O2": 7, "H2O": 8, "CO": 9}
# n - 1 = A (1 + B / wavelength_um^2) as (A, B), for refractive-index formulas 7-9
# (O2 and CO: Penndorf 1957; H2O: air scaled by 0.85, Ranjan & Sasselov 2017)
CAUCHY_GASES = {7: (26.63e-5, 5.07e-3), 8: (24.4e-5, 5.67e-3), 9: (32.7e-5, 8.1e-3)}
# collision-induced absorption: (file, partner A, partner B)
CIA_PAIRS = [
    ("H2-H2", "H2", "H2"), ("H2-He", "H2", "He"), ("H2-H", "H2", "H"),
    ("N2-N2", "N2", "N2"), ("N2-H2", "N2", "H2"), ("CO2-CO2", "CO2", "CO2"),
    ("CH4-CH4", "CH4", "CH4"), ("N2-O2", "N2", "O2"), ("O2-O2", "O2", "O2"), ("H2-CH4", "H2", "CH4"),
    ("CO2-CH4", "CO2", "CH4"), ("CO2-H2", "CO2", "H2"), ("N2-CH4", "N2", "CH4"),
    ("H2O-H2O", "H2O", "H2O"), ("H2O-N2", "H2O", "N2"),     # MT_CKD water continuum
]


# ---------------------------------------------------------------------------
# static data
# ---------------------------------------------------------------------------
def wavelength_grid(cfg: Config) -> np.ndarray:
    r = cfg.radiation
    start = np.log10(r.lambda_low)
    dl = (np.log10(r.lambda_high) - start) / (r.nlambda - 1.0)
    return 10.0 ** (start + np.arange(r.nlambda) * dl) * 1e9      # nm


def rayleigh_cross_section(wl_nm: np.ndarray, ref_idx_type: int) -> np.ndarray:
    """Rayleigh cross-section [cm2] of one gas; ``ref_idx_type`` names its refractive-index formula."""
    dens = 101325.0 / KBOLTZMANN / 273.0 * 1e-6
    if ref_idx_type == 6:   # H2: Dalgarno (1962)
        a = wl_nm * 10.0
        return 8.14e-13 * a**-4 + 1.28e-6 * a**-6 + 1.61 * a**-8
    x = wl_nm / 1000.0
    if ref_idx_type == 0:
        n = 1 + 5792105e-8 / (238.0185 - x**-2.0) + 167917e-8 / (57.362 - x**-2.0)
    elif ref_idx_type == 1:
        w = 1.0 / np.clip(wl_nm, 480.0, 1800.0) ** 2 * 1e6
        n = 1 + 1e-5 * (0.154489 / (0.0584738 - w) + 8309.1927 / (210.92417 - w) + 287.64190 / (60.122959 - w))
    elif ref_idx_type == 2:
        n = 1 + 0.01470091 / (423.98 - x**-2.0)
    elif ref_idx_type == 3:
        xc = np.clip(x, 0.145, 2.06)
        n = np.where(xc > 0.47,
                     1 + 68.5520e-6 + 32431.57e-6 * xc**2 / (144 * xc**2 - 1),
                     1 + 1.9662731 / (22086.66 - xc**-2) + 2.7450825e-2 / (133.85688 - xc**-2))
    elif ref_idx_type == 4:
        n = np.full_like(x, 1.00038)
    elif ref_idx_type == 5:
        n = np.full_like(x, 1.00045)
    elif ref_idx_type in CAUCHY_GASES:
        a, b = CAUCHY_GASES[ref_idx_type]
        n = 1 + a * (1 + b / x**2)
    else:
        raise NotImplementedError(f"ref_idx_type {ref_idx_type}")
    n = np.maximum(n, 1.0)
    return 1.061 * 8.0 * PI**3 * (n**2 - 1) ** 2 / 3.0 / (wl_nm * 1e-7) ** 4 / dens**2


def _read_star(cfg: Config, wl_nm: np.ndarray) -> np.ndarray:
    a = np.loadtxt(cfg.path(cfg.planet.star_spectrum))
    flux = np.interp(wl_nm, a[:, 0], a[:, 1], left=0.0, right=0.0)
    flux = flux / cfg.orbit_au**2 * cfg.planet.faint_sun
    p = cfg.planet
    if p.uv_multiply:
        flux = np.where(wl_nm < 200, flux * p.fuv_mult,
               np.where(wl_nm < 300, flux * p.muv_mult,
               np.where(wl_nm < 400, flux * p.nuv_mult, flux)))
    return flux


def _read_opacity(path: Path, nuv: int, cache_dir: Path) -> np.ndarray:
    """Return table[nuv, NPRESSURE, NTEMP] in m2 plus its (T, P) axes, cached."""
    key = cache_dir / f"{path.parent.name}_{path.stem}_{path.stat().st_mtime_ns}_{nuv}.npz"
    if key.exists():
        z = np.load(key)
        return z["tab"], z["T"], z["P"]
    tok = np.array(path.read_text().split(), dtype=float)
    nT, nP = 20, 10
    T, P = tok[:nT], tok[nT:nT + nP]
    body = tok[nT + nP:]
    nlam = body.size // (1 + nP * (nT + 1))
    body = body.reshape(nlam, 1 + nP * (nT + 1))[:nuv, 1:].reshape(nuv, nP, nT + 1)[:, :, 1:]
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(key, tab=body, T=T, P=P)
    return body, T, P


def _interp_TP(tab, T, P, tl, pl):
    """Linear in T, linear in log P (clamped to the table), -> (nlayer, nuv) cm2."""
    t = np.clip(tl, T[0], T[-1])
    p = np.clip(pl, P[0], P[-1])
    it = np.clip(np.searchsorted(T, t, side="right") - 1, 0, T.size - 2)
    ip = np.clip(np.searchsorted(P, p, side="right") - 1, 0, P.size - 2)
    ft = ((t - T[it]) / (T[it + 1] - T[it]))[:, None]
    fp = ((np.log(p) - np.log(P[ip])) / (np.log(P[ip + 1]) - np.log(P[ip])))[:, None]
    out = np.empty((tl.size, tab.shape[0]))
    for l in range(tl.size):
        f1 = tab[:, ip[l], it[l]] + ft[l] * (tab[:, ip[l], it[l] + 1] - tab[:, ip[l], it[l]])
        f2 = tab[:, ip[l] + 1, it[l]] + ft[l] * (tab[:, ip[l] + 1, it[l] + 1] - tab[:, ip[l] + 1, it[l]])
        out[l] = f1 + fp[l] * (f2 - f1)
    return np.maximum(out * 1e4, 0.0)


def _read_cia(path: Path, wl_nm: np.ndarray, tl: np.ndarray, cache_dir: Path) -> np.ndarray:
    """CIA coefficient per layer: linear in wavelength, log in temperature (no extrapolation)."""
    nuv = wl_nm.size
    key = cache_dir / f"{path.stem}_{path.stat().st_mtime_ns}.npz"
    if key.exists():
        z = np.load(key); wave, cia = z["wave"], z["cia"]
    else:
        lines = path.read_text().splitlines()[1:]
        arr = np.array([l.split() for l in lines if l.strip()], dtype=float)
        wave, cia = arr[:, 0], arr[:, 1:]
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(key, wave=wave, cia=cia)
    Tg = 100.0 * np.arange(1, 21)
    t = np.clip(tl, 100.0, 2000.0)
    jt = np.clip(np.searchsorted(Tg, t, side="right") - 1, 0, 18)
    ft = (np.log(t) - np.log(Tg[jt])) / (np.log(Tg[jt + 1]) - np.log(Tg[jt]))
    iw = np.clip(np.searchsorted(wave, wl_nm, side="right") - 1, 0, wave.size - 2)
    fw = (wl_nm - wave[iw]) / (wave[iw + 1] - wave[iw])
    inside = (wl_nm >= wave[0]) & (wl_nm <= wave[-1])
    out = np.zeros((tl.size, nuv))
    for l in range(tl.size):
        c0 = cia[iw, jt[l]] + fw * (cia[iw + 1, jt[l]] - cia[iw, jt[l]])
        c1 = cia[iw, jt[l] + 1] + fw * (cia[iw + 1, jt[l] + 1] - cia[iw, jt[l] + 1])
        out[l] = np.where(inside, c0 + ft[l] * (c1 - c0), 0.0)
    return out


@dataclass
class _Static:
    nuv: int
    wl: np.ndarray            # (nuv,) nm
    solar: np.ndarray
    ray_col: np.ndarray       # species columns that scatter
    crossr: np.ndarray        # (n_scatterers, nuv) Rayleigh cross-sections [cm2]
    cross: np.ndarray         # (nP, nuv)
    crosst: np.ndarray
    qy: np.ndarray
    qyt: np.ndarray
    qysum: np.ndarray         # (nP,)
    p_col: np.ndarray         # reactant column of each photolysis reaction
    gas_col: np.ndarray       # (ng,)
    gas_opac: np.ndarray      # (ng, nl, nuv)
    cia_a: np.ndarray         # (nc,) species columns of the two partners
    cia_b: np.ndarray
    cia: np.ndarray           # (nc, nl, nuv)
    Wrate: np.ndarray         # (nP, nuv) integration weights incl. lambda/(hc)
    iref: int


class Photolysis:
    """Radiative transfer + photolysis rates for a given model."""

    def __init__(self, cfg: Config, atm: Atmosphere, species: SpeciesTable, lib,
                 p_std: np.ndarray, nsp: int, cache_dir: str | Path | None = None,
                 xs_files: dict | None = None):
        self.cfg, self.atm, self.nsp = cfg, atm, nsp
        rcfg = cfg.radiation
        cache = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "exochem"
        wl_all = wavelength_grid(cfg)
        nuv = int(np.where(wl_all <= rcfg.wave_max)[0].max()) + 1
        wl = wl_all[:nuv]
        col_of = {n: int(s) - 1 for n, s in zip(species.name, species.std)}          # species name -> density-table column
        nl = atm.nlayer

        solar = _read_star(cfg, wl_all)[:nuv]
        # photolysis cross sections / quantum yields
        P = lib.P[np.asarray(p_std) - 1] if len(p_std) else np.zeros((0, 8), int)
        nP = len(P)
        cross, crosst, qy, qyt = (np.zeros((nP, nuv)) for _ in range(4))
        name_of = dict(zip(species.std.tolist(), species.name))
        name_of.update(xs_files or {})                # file names found by structure
        for k, row in enumerate(P):
            react, qytype = int(row[0]), int(row[7])
            data = np.loadtxt(cfg.path(cfg.paths.photo_dir) / name_of[react], ndmin=2)
            w = data[:, 0]
            f = lambda col: np.interp(wl, w, data[:, col], left=0.0, right=0.0)
            cross[k], crosst[k] = f(1), f(2)
            qy[k], qyt[k] = f(2 * qytype + 1), f(2 * qytype + 2)

        # integration weights for J: trapezoid over [imin, imax) like the C code
        hc = HPLANCK * CLIGHT
        W = np.zeros((nP, nuv))
        wfac = wl * 1e-13 / hc
        for k, row in enumerate(P):
            imin = int(np.where((wl <= row[4]))[0].max()) if (wl <= row[4]).any() else 0
            imax = int(np.where((wl <= row[5]))[0].max()) if (wl <= row[5]).any() else 0
            idx = np.arange(imin, imax)          # the C code integrates points imin..imax-1
            if idx.size < 2:
                continue
            d = np.diff(wl[idx])
            tw = np.zeros(idx.size)
            tw[:-1] += d / 2
            tw[1:] += d / 2
            W[k, idx] = tw * wfac[idx]
        if not cfg.planet.tidelock:
            W = W / 2.0
        iref = int(np.where((wl <= 300.0) & (wl <= rcfg.wave_max))[0].max())

        # gas opacities not tied to photolysis (only species that are in the model matter)
        gcols, gops = [], []
        for stem, nm in OPACITY_GASES.items():
            if nm in col_of:
                tab, T, Pg = _read_opacity(cfg.path(cfg.paths.opacity_dir) / f"opac{stem}.dat", nuv, cache)
                gcols.append(col_of[nm])
                gops.append(_interp_TP(tab, T, Pg, atm.tl, atm.pl))
        ca, cb, cia = [], [], []
        for stem, a, b in CIA_PAIRS:
            if (a in col_of) and (b in col_of):
                ca.append(col_of[a])
                cb.append(col_of[b])
                cia.append(_read_cia(cfg.path(cfg.paths.opacity_dir) / f"{stem}_CIA.dat", wl, atm.tl, cache))

        ray_std = [k for k in RAYLEIGH_GASES if k in col_of]                 # species names
        ray_col = np.array([col_of[k] for k in ray_std], int)
        self.st = _Static(
            nuv=nuv, wl=wl, solar=solar, ray_col=ray_col, crossr=np.array([rayleigh_cross_section(wl, RAYLEIGH_GASES[k]) for k in ray_std]).reshape(len(ray_std), nuv),
            cross=cross, crosst=crosst, qy=qy, qyt=qyt, qysum=P[:, 6].astype(float) if nP else np.zeros(0),
            p_col=P[:, 0] - 1 if nP else np.zeros(0, int),
            gas_col=np.array(gcols, int), gas_opac=np.array(gops).reshape(len(gcols), nl, nuv),
            cia_a=np.array(ca, int), cia_b=np.array(cb, int), cia=np.array(cia).reshape(len(ca), nl, nuv),
            Wrate=W, iref=iref)

        # temperature used for T-dependent cross sections
        tcl = np.clip(atm.tl, rcfg.tdep_min, rcfg.tdep_max)
        te = np.empty(nl + 1)
        te[0], te[nl] = atm.tl[0], atm.tl[-1]
        te[1:nl] = 0.5 * (atm.tl[:-1] + atm.tl[1:])
        te = np.clip(te, rcfg.tdep_min, rcfg.tdep_max)
        self._tlayer, self._tedge = jnp.asarray(tcl - 295.0), jnp.asarray(te - 295.0)
        self._jit = jax.jit(self._compute)
        self._consts = {k: jnp.asarray(v) for k, v in vars(self.st).items() if isinstance(v, np.ndarray)}
        k, i, excess = negative_excess(cross, crosst, tcl - 295.0)
        self._consts.update(neg_k=jnp.asarray(k), neg_i=jnp.asarray(i), neg_excess=jnp.asarray(excess))
        self.last_radiation = None

    # ------------------------------------------------------------------
    def _compute(self, xx, c):
        cfg, atm = self.cfg, self.atm
        rc = cfg.radiation
        nl, nuv = atm.nlayer, self.st.nuv
        MM, thick = jnp.asarray(atm.MM), atm.thickl
        n = xx                                              # (nl, nsp) number densities
        nq = n[:, c["p_col"]] / c["qysum"][None]                      # (nl, nP)
        wa = nq @ c["cross"] + (nq @ c["crosst"]) * self._tlayer[:, None]
        wa = wa.at[:, c["neg_i"]].add(nq[:, c["neg_k"]] * c["neg_excess"])      # no negative cross sections
        if c["gas_col"].size:
            wa += jnp.einsum("lg,gli->li", n[:, c["gas_col"]], c["gas_opac"])
        if c["cia_a"].size:
            wa += jnp.einsum("lc,cli->li", n[:, c["cia_a"]] * n[:, c["cia_b"]], c["cia"])
        ws = n[:, c["ray_col"]] @ c["crossr"]               # sum_i n_i * sigma_i
        tau_l = (wa + ws) * thick                             # (nl, nuv) per layer
        optd = jnp.concatenate([jnp.cumsum(tau_l[::-1], axis=0)[::-1], jnp.zeros((1, nuv))])  # (nl+1, nuv)
        mu = jnp.cos(jnp.radians(self.cfg.planet.zenith_angle))
        rad = c["solar"][None, :] * jnp.exp(-optd / mu)        # (nl+1, nuv) edge 0 = bottom
        if rc.diffuse:
            rad = rad + self._diffuse(wa, ws, tau_l, c["solar"], c["wl"])
        return rad, optd

    def _diffuse(self, wa, ws, tau_l, solar, wl):
        rc, planet = self.cfg.radiation, self.cfg.planet
        nl, nuv = wa.shape
        nmax = int(np.ceil(rc.tau_max / rc.tau_threshold))
        mu = jnp.cos(jnp.radians(planet.zenith_angle))
        w = jnp.where(ws > 0, ws / jnp.where(wa + ws > 0, wa + ws, 1.0), 0.0)
        w = jnp.clip(w, 1e-13, 0.9999999999999)
        # top -> bottom ordering as in the C code
        tau_r, w_r = tau_l[::-1], w[::-1]
        tc = jnp.concatenate([jnp.zeros((1, nuv)), _seq_cumsum(tau_r)])            # (nl+1, nuv)
        wc = jnp.concatenate([w_r[:1], 0.5 * (w_r[:-1] + w_r[1:]), w_r[-1:]])
        gc = jnp.zeros_like(wc)
        surf = jnp.where(wl > 3000.0, 1.0 - rc.psurf_em, rc.psurf_ab)
        res = jax.vmap(lambda tc_, wc_, gc_, s_, sr_: _two_stream(
            tc_, wc_, gc_, s_, sr_, mu, nmax, rc.tau_max, rc.tau_threshold, rc.delta_adjust),
            in_axes=(1, 1, 1, 0, 0))(tc, wc, gc, solar, surf)                      # (nuv, nl+1) top->bottom
        return res.T[::-1]                                                        # (nl+1, nuv) bottom-first

    # ------------------------------------------------------------------
    def radiation(self, xx_full: np.ndarray):
        return self._jit(jnp.asarray(xx_full), self._consts)

    def rates(self, xx_full: np.ndarray, radiation=None) -> np.ndarray:
        """Photolysis rate coefficients J, shape (nlayer, nP) [s-1]."""
        rad = self.radiation(xx_full)[0] if radiation is None else radiation
        return np.asarray(_photorates(rad, self._tedge, self._consts, self.cfg.orbit_au, self.st.iref))


def negative_excess(cross, crosst, dT):
    """What the linear temperature correction takes below zero.

    ``cross + crosst * dT`` (nP, nuv) is evaluated for every temperature offset ``dT`` (nl,).  Returns the
    (reaction, wavelength) indices that go negative at any of them and, for those, the amount (nl, n) that
    has to be added back so that the corrected cross section is never below zero.
    """
    low, high = (cross + crosst * t for t in (np.min(dT), np.max(dT)))   # linear in T: the extremes suffice
    k, i = np.nonzero((low < 0) | (high < 0))
    return k, i, np.maximum(-(cross[k, i] + crosst[k, i] * np.asarray(dT)[:, None]), 0.0)


def _seq_cumsum(x):
    def step(carry, v):
        carry = carry + v
        return carry, carry
    _, out = jax.lax.scan(step, jnp.zeros(x.shape[1:]), x)
    return out


def _photorates(rad, tedge, c, orbit, iref):
    # rad: (nl+1, nuv) edges bottom->top; J at layer centres = mean of adjacent edges
    nl1 = rad.shape[0]

    def one(args):
        cr, crt, q, qt, Wk = args
        # the linear temperature corrections are floored at zero: far from 295 K they can cross it
        cse = (jnp.maximum(cr[None] + crt[None] * tedge[:, None], 0.0)
               * jnp.maximum(q[None] + qt[None] * tedge[:, None], 0.0))
        return (cse * rad * Wk[None]).sum(axis=1)                                 # (nl+1,)

    J1 = jax.lax.map(one, (c["cross"], c["crosst"], c["qy"], c["qyt"], c["Wrate"]))  # (nP, nl+1)
    return (0.5 * (J1[:, :-1] + J1[:, 1:])).T


def _two_stream(tc, wc, gc, solar, surfref, mu, nmax, tau_max, tau_thr, delta_adjust):
    """Diffuse actinic flux at the ``nl+1`` edges (top -> bottom) for one wavelength."""
    total = tc[-1]
    active = total > 0.1
    surfref = jnp.where(total > tau_max, 0.0, surfref)
    capped = jnp.minimum(total, tau_max)
    ntau = jnp.clip(jnp.ceil(capped / tau_thr), 1, nmax).astype(int)
    tau1 = capped / ntau
    j = jnp.arange(nmax + 1)
    tc1 = j * tau1                                           # tc[0] = 0
    wc1 = jnp.interp(tc1, tc, wc, left=0.0, right=0.0)
    gc1 = jnp.interp(tc1, tc, gc, left=0.0, right=0.0)
    w1 = 0.5 * (wc1[:-1] + wc1[1:])
    g1 = 0.5 * (gc1[:-1] + gc1[1:])
    tau = jnp.full(nmax, tau1)
    if delta_adjust:
        tau = tau * (1 - w1 * g1 * g1)
        w1, g1 = (1 - g1 * g1) * w1 / (1 - w1 * g1 * g1), g1 / (1 + g1)
    g1_, g2_ = (7.0 - (4.0 + 3.0 * g1) * w1) / 4.0, -(1.0 - (4.0 - 3.0 * g1) * w1) / 4.0
    g3_ = (2.0 - 3.0 * g1 * mu) / 4.0
    g4_ = 1.0 - g3_
    lam = jnp.sqrt(g1_ * g1_ - g2_ * g2_)
    gam = (g1_ - lam) / g2_
    ex = jnp.exp(-lam * tau)
    e1, e2, e3, e4 = 1 + gam * ex, 1 - gam * ex, gam + ex, gam - ex
    den = lam * lam - 1.0 / mu / mu
    a_p = ((g1_ - 1.0 / mu) * g3_ + g2_ * g4_) / den
    a_m = ((g1_ + 1.0 / mu) * g4_ + g2_ * g3_) / den
    ex0, ex1 = jnp.exp(-tc1[:-1] / mu), jnp.exp(-tc1[1:] / mu)
    CP0, CP1 = solar * w1 * ex0 * a_p, solar * w1 * ex1 * a_p
    CM0, CM1 = solar * w1 * ex0 * a_m, solar * w1 * ex1 * a_m
    # --- assemble the tridiagonal system (0-based sublayer index s = j-1) ---
    n2 = 2 * nmax
    A, B, D, E = (jnp.zeros(n2) for _ in range(4))
    s = jnp.arange(nmax - 1)                                   # j = s+1 in 1..nmax-1
    valid = (s + 1) < ntau
    e1j, e2j, e3j, e4j = e1[:-1], e2[:-1], e3[:-1], e4[:-1]
    e1n, e2n, e3n, e4n = e1[1:], e2[1:], e3[1:], e4[1:]
    CP0n, CP1j, CM0n, CM1j = CP0[1:], CP1[:-1], CM0[1:], CM1[:-1]
    # rows l = 2j+1 (1-based) -> index 2j ; rows l = 2j -> index 2j-1
    odd = (jnp.stack([e2j * e3j - e4j * e1j, e1j * e1n - e3j * e3n, e3j * e4n - e1j * e2n,
                      e3j * (CP0n - CP1j) - e1j * (CM0n - CM1j)]))
    even = (jnp.stack([e2n * e1j - e3j * e4n, e2j * e2n - e4j * e4n, e1n * e4n - e2n * e3n,
                       e2n * (CP0n - CP1j) - e4n * (CM0n - CM1j)]))
    jj = s + 1
    A = A.at[2 * jj].set(jnp.where(valid, odd[0], 0.0))
    B = B.at[2 * jj].set(jnp.where(valid, odd[1], 1.0))
    D = D.at[2 * jj].set(jnp.where(valid, odd[2], 0.0))
    E = E.at[2 * jj].set(jnp.where(valid, odd[3], 0.0))
    A = A.at[2 * jj - 1].set(jnp.where(valid, even[0], 0.0))
    B = B.at[2 * jj - 1].set(jnp.where(valid, even[1], 1.0))
    D = D.at[2 * jj - 1].set(jnp.where(valid, even[2], 0.0))
    E = E.at[2 * jj - 1].set(jnp.where(valid, even[3], 0.0))
    # first equation
    B = B.at[0].set(e1[0]); D = D.at[0].set(-e2[0]); E = E.at[0].set(-CM0[0]); A = A.at[0].set(0.0)
    # last equation (index 2*ntau-1)
    L = 2 * ntau - 1
    ek = lambda a: a[ntau - 1]
    A = A.at[L].set(ek(e1) - surfref * ek(e3))
    B = B.at[L].set(ek(e2) - surfref * ek(e4))
    D = D.at[L].set(0.0)
    E = E.at[L].set(-ek(CP1) + surfref * ek(CM1) + surfref * mu * solar * jnp.exp(-tc1[ntau] / mu))
    # rows beyond the last: decoupled identity
    beyond = jnp.arange(n2) > L
    A = jnp.where(beyond, 0.0, A); B = jnp.where(beyond, 1.0, B); D = jnp.where(beyond, 0.0, D); E = jnp.where(beyond, 0.0, E)
    # --- solve (C: backward elimination, then forward substitution) ---
    def back(carry, row):
        AS1, DS1 = carry
        a, b, d, e = row
        x = 1.0 / (b - d * AS1)
        AS, DS = a * x, (e - d * DS1) * x
        return (AS, DS), (AS, DS)
    # last row has D = 0 so the initial carry is irrelevant
    _, (AS, DS) = jax.lax.scan(back, (0.0, 0.0), (A[::-1], B[::-1], D[::-1], E[::-1]))
    AS, DS = AS[::-1], DS[::-1]

    def fwd(yprev, row):
        a_s, d_s = row
        y = d_s - a_s * yprev
        return y, y
    _, Y = jax.lax.scan(fwd, 0.0, (AS, DS))
    Y1, Y2 = Y[0::2], Y[1::2]                                 # j = 1..nmax
    af0 = 2.0 * (Y1[0] * e3[0] - Y2[0] * e4[0] + CP0[0])
    afj = 2.0 * (Y1 * (e1 + e3) + Y2 * (e2 + e4) + CP1 + CM1)
    aflux = jnp.concatenate([af0[None], afj])                 # (nmax+1,)
    # interpolate back to the original optical-depth edges; 0 outside [0, tc1[ntau]]
    jgrid = jnp.arange(nmax + 1)
    xp = jnp.where(jgrid <= ntau, tc1, tc1[ntau] + (jgrid - ntau) * 1e30)
    d = jnp.interp(tc, xp, aflux)
    d = jnp.where(tc <= tc1[ntau], d, 0.0)
    d = jnp.where(d > 0.0, d, 0.0)
    return jnp.where(active, d, 0.0)
