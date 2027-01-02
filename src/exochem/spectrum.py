"""Transmission and emission spectra of a finished model, calculated by PLATON.

PLATON (https://github.com/ideasrule/platon) is used as an external, optional program: this module writes the
profile and abundances of a model result to a file, runs PLATON on it in a separate interpreter
(``spectrum.platon_python``, or the current one if it has PLATON), and reads the spectra back.  No PLATON code is
part of exochem.

Species are matched to PLATON's names by their molecular structure, not by their label, because every mechanism
(RMG's in particular) names molecules its own way: ``COS``, ``OCS`` and ``SCO`` are all PLATON's ``OCS``
(:func:`platon_names`).

Inputs, all from the output directory of the run and the configuration: ``Concentration.dat`` (temperature,
pressure and number densities), the planet mass and radius, and the star radius and temperature
(``spectrum.star_radius_rsun``, ``spectrum.t_star``).  ``planet.radius_m`` is given to PLATON as it is, as the
radius at 1 bar (``spectrum.radius_1bar_m`` replaces it).

Results: ``<out_dir>/Spectrum_transit.dat`` and ``Spectrum_eclipse.dat`` (wavelength [um], depth) binned to
``spectrum.resolution``, and ``plots/spectrum.png``.

Comparison with a measurement (``spectrum.observation``, read by ``exochem.observation``): the transit spectrum is
calculated in exactly the wavelength bins of the data, an optional constant offset is fitted for each instrument, and ``Spectrum_compare.dat`` and
``plots/spectrum_compare.png`` hold the data, the model, the residuals and, for every molecule in ``spectrum.remove``,
the model without that molecule.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .chemistry.species import Adjacency, Atom
from .chemistry.specieslist import build_species
from .observation import read_observation

R_SUN = 6.957e8                  # [m]


# PLATON name -> (spin multiplicity, atoms, bonded atom pairs) of the molecule it has opacity for (ground state).
# Entries for molecules that PLATON does not ship are harmless and ready for opacity tables that are added later.
_MOLECULES = {
    "H2": (1, "H H", "01"), "H": (2, "H", ""), "He": (1, "He", ""), "H2O": (1, "O H H", "01 02"),
    "CH4": (1, "C H H H H", "01 02 03 04"), "CH3": (2, "C H H H", "01 02 03"), "C": (3, "C", ""),
    "CO": (1, "C O", "01"), "CO2": (1, "C O O", "01 02"), "O": (3, "O", ""), "O2": (3, "O O", "01"),
    "O3": (1, "O O O", "01 12"), "OH": (2, "O H", "01"), "N": (4, "N", ""), "N2": (1, "N N", "01"),
    "NH3": (1, "N H H H", "01 02 03"), "NO": (2, "N O", "01"), "NO2": (2, "N O O", "01 02"),
    "HCN": (1, "C H N", "01 02"), "C2H2": (1, "C C H H", "01 02 13"), "C2H4": (1, "C C H H H H", "01 02 03 14 15"),
    "C2H6": (1, "C C H H H H H H", "01 02 03 04 15 16 17"), "CH2O": (1, "C O H H", "01 02 03"),
    "S": (3, "S", ""), "S2": (3, "S S", "01"), "SH": (2, "S H", "01"), "H2S": (1, "S H H", "01 02"),
    "SO": (3, "S O", "01"), "SO2": (1, "S O O", "01 02"), "OCS": (1, "C O S", "01 02"), "CS": (1, "C S", "01"),
    "CS2": (1, "C S S", "01 02"), "H2CS": (1, "C S H H", "01 02 03"), "NS": (2, "N S", "01"),
    "PH3": (1, "P H H H", "01 02 03"), "SiO": (1, "Si O", "01"), "TiO": (3, "Ti O", "01"), "VO": (4, "V O", "01"),
    "FeH": (4, "Fe H", "01"), "Na": (2, "Na", ""), "K": (2, "K", ""), "Ca": (1, "Ca", ""), "Ti": (3, "Ti", ""),
    "Fe": (5, "Fe", ""), "Ni": (3, "Ni", ""),
}


def _molecule(multiplicity: int, atoms: str, pairs: str) -> Adjacency:
    symbols = atoms.split()
    bonds = [dict() for _ in symbols]
    for pair in pairs.split():
        i, j = int(pair[0]), int(pair[1])
        bonds[i][j] = bonds[j][i] = "-"
    return Adjacency([Atom(s) for s in symbols], bonds, multiplicity)


def platon_names(names, structures: dict) -> list:
    """PLATON's name for every species in ``names``, found from its structure (``structures``: name -> Adjacency).

    Atoms, connectivity and spin multiplicity have to agree; bond orders and charges are ignored, so resonance forms
    match, while isomers (HCN / HNC) and excited states (O(1D), singlet O2) do not.  Returns one entry per species:
    the PLATON name, ``""`` if the molecule is none of those above, or ``"?"`` if its structure is not known.
    """
    reference = {name: _molecule(*spec) for name, spec in _MOLECULES.items()}
    out = []
    for name in names:
        adj = structures.get(name)
        if adj is None:
            out.append("?")
            continue
        out.append(next((key for key, ref in reference.items() if adj.same_as(ref, strict=False)), ""))
    return out


def _structures(cfg, log) -> dict:
    """name -> Adjacency of the species in the mechanism files of the configuration."""
    p = cfg.paths
    try:
        species = build_species(cfg.path(p.rmg_species) if p.rmg_species else None,
                                cfg.path(p.manual_species) if p.manual_species else None, cfg.path(p.photolysis_dir))
    except (OSError, ValueError) as e:
        log(f"[exochem] cannot read the species structures ({e}); PLATON species are matched by name")
        return {}
    return {name: adj for name, _, adj, _ in species}


def read_result(path) -> dict:
    """Temperature, pressure and mixing ratios of a Concentration.dat, bottom layer first."""
    with open(path) as f:
        head = f.readline().split()
    a = np.loadtxt(path, skiprows=2)
    n = a[:, 5:]
    return dict(names=head[5:], temperature=a[:, 3], pressure=a[:, 4],
                mixing_ratio=n / n.sum(1, keepdims=True))


def bin_spectrum(wl_um, depth, resolution: float):
    """Average a spectrum in logarithmic wavelength bins of the given resolving power."""
    o = np.argsort(wl_um)
    wl, d = np.asarray(wl_um)[o], np.asarray(depth)[o]
    nbin = max(2, int(np.ceil(np.log(wl[-1] / wl[0]) * resolution)) + 1)
    edges = np.geomspace(wl[0], wl[-1] * (1 + 1e-9), nbin)
    idx = np.digitize(wl, edges)
    xs, ys = [], []
    for i in range(1, nbin):
        m = idx == i
        if m.any():
            xs.append(wl[m].mean())
            ys.append(d[m].mean())
    return np.array(xs), np.array(ys)


def compare_with_observation(obs, err, model, fit_offset: bool, instrument=None, n_fitted: int = 0):
    """Offsets and reduced chi-square of ``model`` against the data.

    Every instrument gets its own offset, the mean of (data - model) there weighted by 1/error^2 (the shift that
    gives the smallest chi-square), applied only if ``fit_offset``.  The degrees of freedom are reduced by the number of offsets and by ``n_fitted`` other fitted
    parameters.  Returns ``(offset of every point, shifted model, chi2, reduced chi2)``.
    """
    group = np.zeros(len(obs), int) if instrument is None else np.unique(np.asarray(instrument), return_inverse=True)[1]
    offset = np.zeros(len(obs))
    if fit_offset:
        for g in np.unique(group):
            use = group == g
            offset[use] = np.average(obs[use] - model[use], weights=err[use] ** -2)
    shifted = model + offset
    chi2 = float(np.sum(((obs - shifted) / err) ** 2))
    dof = max(1, len(obs) - (len(np.unique(group)) if fit_offset else 0) - n_fitted)
    return offset, shifted, chi2, chi2 / dof


def run_spectrum(cfg, star_radius_rsun=None, t_star=None, platon_python=None, verbose=True) -> dict:
    """Calculate the spectra of ``cfg.spectrum.kinds`` from the finished model in ``cfg.out_dir``."""
    s = cfg.spectrum
    log = print if verbose else (lambda *a, **k: None)
    rs = star_radius_rsun or s.star_radius_rsun
    ts = t_star or s.t_star
    if not rs or not ts:
        raise SystemExit("set spectrum.star_radius_rsun and spectrum.t_star in the configuration "
                         "(or --star-radius and --t-star)")
    out = cfg.out_dir
    res_file = cfg.concentration_file
    if not res_file.exists():
        raise SystemExit(f"no model result: {res_file} does not exist (run the model first)")
    r = read_result(res_file)
    r_ref = s.radius_1bar_m or cfg.planet.radius_m
    log(f"[exochem] planet radius given to PLATON: {r_ref / 1e3:.0f} km")
    mass = s.mass_kg if s.mass_kg > 0 else cfg.planet.mass_kg
    keys = platon_names(r["names"], _structures(cfg, log))
    obs = read_observation(cfg.path(s.observation), s.observation_columns, s.observation_units) if s.observation else None
    if obs is not None:
        log(f"[exochem] data: {obs.summary}")
    if obs is not None and "transit" not in s.kinds:
        raise SystemExit("spectrum.observation is a transmission spectrum: add transit to spectrum.kinds")
    if s.fit_haze and obs is None:
        raise SystemExit("spectrum.fit_haze needs spectrum.observation to fit to")

    py = platon_python or s.platon_python or sys.executable
    py = str(Path(py).expanduser())
    worker = Path(__file__).with_name("_platon_worker.py")
    with tempfile.TemporaryDirectory() as tmp:
        extra_in = {}
        if obs is not None:
            wl_o, hw_o = obs.wavelength, obs.half_width
            extra_in["bins_m"] = np.column_stack([wl_o - hw_o, wl_o + hw_o]) * 1e-6
            if s.fit_haze:
                log("[exochem] fitting the haze to the data (many PLATON runs, this takes longer) ...")
                extra_in.update(data=obs.depth, data_error=obs.error, fit_offset=s.fit_offset,
                                data_group=np.unique(obs.instrument, return_inverse=True)[1])
        np.savez(Path(tmp) / "input.npz", names=np.array(r["names"]), platon_names=np.array(keys),
                 molecules=np.array(list(_MOLECULES)), pressure=r["pressure"],
                 temperature=r["temperature"], mixing_ratio=r["mixing_ratio"], kinds=np.array(list(s.kinds)),
                 star_radius=rs * R_SUN, planet_mass=mass, planet_radius=r_ref, t_star=ts,
                 scat=np.array([s.scattering_factor, s.scattering_slope, s.scattering_ref_um * 1e-6]),
                 remove=np.array(list(s.remove), dtype=str), **extra_in)
        proc = subprocess.run([py, "-I", str(worker), str(Path(tmp) / "input.npz"), tmp], capture_output=True, text=True)
        if proc.returncode != 0:
            tail = "\n".join(l for l in proc.stderr.splitlines() if "Warning" not in l)[-1500:]
            raise SystemExit(f"PLATON failed with {py}:\n{tail}\n(install PLATON in that environment, or set "
                             "spectrum.platon_python to a Python that has it)")
        raw = {k: np.load(Path(tmp) / f"{k}.npy") for k in s.kinds}
        def removed(stem):
            return {p.stem.split("_without_", 1)[1]: np.load(p)[:, 1] for p in Path(tmp).glob(f"{stem}_without_*.npy")}

        without, without_clear = removed("transit"), removed("transit_clear")
        clear = np.load(Path(tmp) / "transit_clear.npy") if (Path(tmp) / "transit_clear.npy").exists() else None
        report = (Path(tmp) / "worker_report.txt").read_text()
        haze = np.load(Path(tmp) / "haze.npy") if (Path(tmp) / "haze.npy").exists() else None
    log(report.rstrip())
    if haze is not None and (haze[1] < 0.01 or haze[1] > 7.99 or not -1.99 < np.log10(haze[0]) < 7.99):
        log("[exochem] note: a fitted haze value is at the edge of its range, so the data hardly constrain it")

    results = {}
    if obs is not None:
        results["compare"] = _write_comparison(cfg, obs, raw["transit"][:, 1], without, log, haze)
        if clear is not None:                       # the same comparison without the haze, with its own offsets
            results["compare_clear"] = _write_comparison(cfg, obs, clear[:, 1], without_clear, log, suffix="_clear")
        else:                                       # the main result is already clear: remove an old _clear version
            for old in (out / "Spectrum_compare_clear.dat", out / "plots" / "spectrum_compare_clear.png"):
                old.unlink(missing_ok=True)
    if clear is not None:
        raw["transit_clear"] = clear
    elif "transit" in raw:
        (out / "Spectrum_transit_clear.dat").unlink(missing_ok=True)
    for kind, a in raw.items():
        wl, d = bin_spectrum(a[:, 0] * 1e6, a[:, 1], s.resolution)
        results[kind] = (wl, d)
        path = out / f"Spectrum_{kind}.dat"
        with open(path, "w") as f:
            f.write(f"# {kind} depth from PLATON; star radius {rs} Rsun, T_star {ts} K; binned to R = {s.resolution:g}\n")
            f.write("# wavelength [um]\tdepth [fraction of the stellar flux]\n")
            f.writelines(f"{x:.6f}\t{y:.8e}\n" for x, y in zip(wl, d))
        log(f"[exochem] wrote {path}")
    plot_spectra({k: v for k, v in results.items() if k in s.kinds}, out / "plots" / "spectrum.png", cfg.name,
                 dpi=cfg.plots.dpi, clear=results.get("transit_clear"))
    (out / "Spectrum_report.txt").write_text(report)
    return results


def _write_comparison(cfg, obs, model, without: dict, log, haze=None, suffix: str = ""):
    """Write ``Spectrum_compare<suffix>.dat`` and ``plots/spectrum_compare<suffix>.png`` for a model in the bins of
    ``obs``; ``suffix`` is "" or "_clear" (no haze)."""
    s, out = cfg.spectrum, cfg.out_dir
    wl, hw, depth, err = obs.wavelength, obs.half_width, obs.depth, obs.error
    if model.shape != depth.shape:
        raise SystemExit(f"PLATON returned {model.shape[0]} bins for {depth.shape[0]} data points")
    offset, shifted, chi2, red = compare_with_observation(depth, err, model, s.fit_offset, obs.instrument,
                                                          n_fitted=0 if haze is None else len(haze))
    per_instrument = {n: float(offset[obs.instrument == n][0]) for n in obs.instruments}
    offsets = ", ".join(f"{n + ' ' if n else ''}{v:+.4e}" for n, v in per_instrument.items())
    names = sorted(without)
    fitted = "" if haze is None else f"; fitted haze: scattering_factor {haze[0]:.4g}, scattering_slope {haze[1]:.3f}"
    path = out / f"Spectrum_compare{suffix}.dat"
    with open(path, "w") as f:
        f.write(f"# transit spectrum vs {s.observation}; model offset {offsets}; chi2 {chi2:.2f}; reduced chi2 {red:.3f}{fitted}\n")
        f.write("# wavelength[um]\thalf_bin[um]\tdata\tdata_error\tmodel\toffset" + "".join(f"\twithout_{n}" for n in names) + "\n")
        for i in range(len(wl)):
            f.write(f"{wl[i]:.6f}\t{hw[i]:.6f}\t{depth[i]:.8e}\t{err[i]:.8e}\t{shifted[i]:.8e}\t{offset[i]:.8e}"
                    + "".join(f"\t{without[n][i] + offset[i]:.8e}" for n in names) + "\n")
    log(f"[exochem] wrote {path}")
    log(f"[exochem] {'clear atmosphere (no haze)' if suffix else 'model'} vs data: offset {offsets} ({'fitted' if s.fit_offset else 'not applied'}), "
        f"chi2 {chi2:.1f} for {len(wl)} points, reduced chi2 {red:.2f}{fitted}")

    # one continuous model curve in the figure: the data of the other instruments are moved onto the first one's offset
    reference = per_instrument[obs.instruments[0]]
    move = offset - reference
    labels = {n: (n or "data") + (f" (moved {-(v - reference) * 1e6:+.0f} ppm)" if v != reference else "")
              for n, v in per_instrument.items()}
    plot_comparison(out / "plots" / f"spectrum_compare{suffix}.png", wl, hw, depth - move, err, model + reference,
                    {n: without[n] + reference for n in names}, red,
                    cfg.name + (", clear atmosphere (no haze)" if suffix else ""), dpi=cfg.plots.dpi,
                    groups={labels[n]: obs.instrument == n for n in obs.instruments})
    return wl, shifted


def plot_comparison(path, wl, hw, depth, err, model, without: dict, reduced_chi2: float, title: str = "",
                    dpi: int = 600, groups: dict | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    groups = groups or {"data": np.ones(len(wl), bool)}
    styles = [(m, c) for m, c in zip("osD^vP*X", ("k", "0.45", "#1f4e79", "#7a4b00", "#2f6b2f", "#5b2a86", "0.25", "0.6"))]
    fig, (ax, rs) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
    for k, (label, m) in enumerate(groups.items()):
        marker, color = styles[k % len(styles)]
        kw = dict(fmt=marker, ms=3, color=color, alpha=0.7)
        ax.errorbar(wl[m], depth[m], xerr=hw[m], yerr=err[m], lw=1, label=label, **kw)
        rs.errorbar(wl[m], (depth[m] - model[m]) / err[m], yerr=1.0, lw=0.8, **kw)
    colors = [f"C{i}" for i in range(10) if i != 3]                  # C3 (red) is the full model
    for i, (n, y) in enumerate(without.items()):
        ax.plot(wl, y, lw=1.3, color=colors[i % len(colors)], label=f"without {n}")
    ax.plot(wl, model, lw=2.5, color="C3", label=f"model (reduced $\\chi^2$ = {reduced_chi2:.2f})")
    ax.set_ylabel("transit depth $(R_p/R_s)^2$")
    ax.legend(fontsize=8, ncol=2)
    ax.set_title(title, fontsize=10)
    rs.axhline(0, color="0.5", lw=0.8)
    rs.set_ylabel("(data - model) / error")
    rs.set_xlabel("wavelength [$\\mu$m]")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def plot_spectra(results: dict, path, title: str = "", dpi: int = 600, clear=None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(results), figsize=(5.5 * len(results), 3.6), squeeze=False)
    for ax, (kind, (wl, d)) in zip(axes[0], results.items()):
        ax.plot(wl, d * (100 if kind == "transit" else 1e6), lw=1.2)
        if kind == "transit" and clear is not None:
            ax.plot(clear[0], clear[1] * 100, lw=1.0, color="0.4", label="clear (no haze)")
            ax.lines[0].set_label("with haze")
            ax.legend(fontsize=8)
        ax.set_xscale("log")
        ax.set_xlabel("wavelength [$\\mu$m]")
        ax.set_ylabel("transit depth [%]" if kind == "transit" else "eclipse depth [ppm]")
        ax.set_xticks([t for t in (0.5, 1, 2, 3, 5, 10, 20) if wl.min() * 0.9 <= t <= wl.max() * 1.1])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_title(f"{title} {kind}".strip(), fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
