"""Run configuration.

One YAML file replaces one ``planet_chem_*.h`` header (plus the compile step).
Use ``exochem convert-header`` to translate an existing header.
"""
from __future__ import annotations

import math
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

S_EARTH = 1361.0           # solar constant [W m-2]
SIGMA_SB = 5.670374419e-8  # Stefan-Boltzmann constant [W m-2 K-4]


@dataclass
class Planet:
    mass_kg: float = 5.972e24
    radius_m: float = 6.371e6
    # Give at most one of orbit_au, insolation, t_eq; the other two are then computed from the star's spectrum.
    orbit_au: float | None = None      # orbital distance [AU]
    insolation: float | None = None    # bolometric flux at the planet [S_earth = 1361 W/m2]
    t_eq: float | None = None          # equilibrium temperature [K]
    albedo: float = 0.0                # Bond albedo, used only to convert t_eq to a flux
    heat_redistribution: float = 0.25  # f in T_eq = (f (1-A) F / sigma)^(1/4); 0.25 full redistribution, 0.5 dayside only
    star_spectrum: str = "Library/Star/gj436.txt"
    zenith_angle: float = 83.0     # mean stellar zenith angle [deg]
    tidelock: bool = True
    faint_sun: float = 1.0
    uv_multiply: bool = False
    # UV boosts, only used when uv_multiply is true
    fuv_mult: float = 1.0e3        # < 200 nm
    muv_mult: float = 1.0e2        # 200-300 nm
    nuv_mult: float = 1.0e1        # 300-400 nm


@dataclass
class Grid:
    zbin: int = 0                  # number of layers; 0 = one fewer than the rows of <out_dir>/tp.dat


@dataclass
class Paths:
    data_root: str = "."           # directory holding Library/ and Condition/
    species_list: str = ""
    # The chemistry comes from three sources (see docs): an RMG-generated YAML with its adjacency-list file,
    # an optional manual YAML with its own adjacency lists, and the photolysis files (reactions, adjacency lists, thermo).
    rmg_yaml: str = ""
    rmg_species: str = ""
    manual_yaml: str = ""
    manual_species: str = ""
    photolysis_dir: str = "reaction/photolysis"
    rmg_transport: str = ""
    manual_transport: str = ""
    henry_file: str = "Library/Henry/henry.dat"
    photo_dir: str = "Library/PhotochemOpa/"
    opacity_dir: str = "Library/Opacity/"
    out_dir: str = "Result/run/"
    restart_file: str = ""         # IMODE 2 input; default <out_dir>/Concentration.dat


@dataclass
class Transport:
    kzz: float = 1.0e8             # uniform eddy diffusion coefficient [cm2/s]
    kzz_file: str = ""             # optional Kzz profile (altitude [km], Kzz [cm2/s]); replaces the uniform kzz
    escape: list = field(default_factory=list)   # species that escape at the top, e.g. [H, H2]; none by default
    mdiff_h2_f: float = 1.0        # H2 escape correction
    rain_factor: float = 0.0
    cloud_density: float = 1.0     # g/m3
    aerosol_size: float = 1.0e-7   # m (diameter)
    saturation_reduction: float = 1.0
    h2so4_radius: float = 1.0e-7    # m, radius of the sulfuric acid droplets; 0 = no droplets
    particle_rainout_days: float = 0.0   # lifetime of droplets under water clouds; 0 = no rain
    h2o_condensation: bool = True     # H2O removed where supersaturated
    nh3_condensation: bool = True     # NH3 removed where supersaturated
    s8_condensation: bool = True      # S8 removed where supersaturated
    h2so4_condensation: bool = True   # H2SO4 into droplets (removed where supersaturated if h2so4_radius is 0)
    nh4sh_condensation: bool = True   # NH3 + H2S -> NH4SH(s) where supersaturated
    # Recompute the mean molecular weight, H/H2 diffusion and escape from the current
    # composition every step. False freezes them at the initial composition (the C behaviour).
    dynamic_composition: bool = True


@dataclass
class Radiation:
    nlambda: int = 16000
    lambda_low: float = 1.0e-7     # m
    lambda_high: float = 2.0e-4    # m
    wave_max: float = 1000.0       # nm; UV-visible transfer limit
    psurf_ab: float = 0.0
    psurf_em: float = 1.0
    delta_adjust: bool = True
    tau_threshold: float = 0.5
    tau_max: float = 100.0
    diffuse: bool = True
    tdep_max: float = 300.0        # K, validity range of T-dep cross sections
    tdep_min: float = 200.0
    update_every: int = 1          # recompute radiation every N steps


@dataclass
class Chemistry:
    threebody: float = 1.0
    collision_limit: bool = True


@dataclass
class Solver:
    imode: int = 0                 # 0 chemical equilibrium, 1 species list, 2 restart from a Concentration.dat
    nmax: int = 500000
    tol: float = 1.0e-20           # convergence on max |dn/dt|/n
    tstep_init: float = 1.0e-18
    tstep_max: float = 1.0e20
    tstep_min: float = 1.0e-25
    tspeed: float = 1.0e200
    tmax_total: float = 1.0e200
    minnum: float = 1.0
    minmix: float = 1.0e-15
    nprint: int = 100
    write_equilibrium: bool = True   # IMODE 0: also write the equilibrium start as Concentration_eq.dat


@dataclass
class Plots:
    """Monitoring figures redrawn while the model runs (drawn by ``exochem.plotting``).

    The figures are PNG files in ``<out_dir>/plots/``.  Solid lines are the current state,
    dashed lines the reference.  Example, in the YAML file::

        plots:
          every: 1000                    # redraw every 1000 iterations
          rate_species: [H, CO]          # production/loss figures for H and CO
          figures: [major, sulfur, rates] # only these figures (leave out for all)
          compare_to: Result/old_run/Concentration.dat

    The same figures can be drawn from a saved result without running:
    ``exochem plots config.yaml --species H,CO``.
    """

    every: int = 100               # redraw every N iterations (0 = off); also once at the end of the run
    dpi: int = 600                 # resolution of every PNG figure [dots per inch]
    # Pressure axis: the range of tp.dat (true) or the fixed limits of the MATLAB scripts, e.g. 0.1 Pa to 1e7 Pa (false).
    y_from_tp: bool = True
    # Which figures to draw; empty = all.  Names: major, organics, nitrogen, sulfur, radicals,
    # minor, elements, tp_profile, evolution, rates.
    figures: tuple = ()
    # Concentration.dat drawn as dashed lines; empty = the state at the start of this run.
    compare_to: str = ""
    # Species for the reaction-budget figure (checkrate): production and loss versus pressure,
    # the largest reactions, and their share of the local turnover.  One rates_<species>.png file
    # per entry.  Give the species name exactly as in the species list (CO, H2O; not H_2O).
    # The figure is skipped, with a warning, for an unknown name.
    rate_species: tuple = ("H",)
    # true: add vertical transport (diffusion, escape, boundary fluxes) as one more term in the budget, so that
    # chemistry + transport balances at steady state; the total source and sink then include it.
    rate_transport: bool = False
    # true: draw the molecular structure of every species of the model into <out_dir>/Species_structures.pdf at the start of each run.
    structures: bool = True


@dataclass
class Evolution:
    """Record and plot the time evolution of the column density of selected species (see ``exochem.evolution``).

    Example, in the YAML file::

        evolution:
          species: [CH4, CO, H2O]      # names as in the species list
          pressure_pa: [100, 10000]    # optional: extra panels with the column above these pressures [Pa]
          every: 10                    # record every 10 iterations (0 = off)

    Results: ``<out_dir>/Evolution.dat`` and ``<out_dir>/plots/evolution.png``.
    """

    species: tuple = ("CH4", "CO", "H2O", "CO2", "NH3", "N2", "H2S")
    pressure_pa: tuple = ()                # optional extra panels: column above these pressures [Pa]
    every: int = 10                        # record every N iterations (0 = off); the first step is always recorded


@dataclass
class Spectrum:
    """Transmission and emission spectra of a finished model, from PLATON (``exochem spectrum``, see ``exochem.spectrum``).

    PLATON is an external program that must be installed separately; it is only called.  Example::

        spectrum:
          kinds: [transit, eclipse]
          star_radius_rsun: 0.23
          t_star: 3000
          platon_python: ~/miniforge3/envs/platon/bin/python
    """

    kinds: tuple = ("transit",)            # transit and/or eclipse
    star_radius_rsun: float = 0.0          # stellar radius [solar radii]; must be set
    t_star: float = 0.0                    # stellar effective temperature [K]; must be set
    platon_python: str = ""                # Python interpreter that has PLATON installed; empty = the current one
    resolution: float = 200.0              # resolving power of the output spectrum (log-spaced bins)
    mass_kg: float = 0.0                   # planet mass for PLATON [kg]; 0 = planet.mass_kg
    radius_1bar_m: float = 0.0             # planet radius at 1 bar for PLATON [m]; 0 = planet.radius_m
    scattering_factor: float = 1.0         # PLATON haze/Rayleigh scattering: cross section = factor * Rayleigh at the reference wavelength (0 = off)
    scattering_slope: float = 4.0          # wavelength dependence, cross section ~ wavelength^-slope (4 = Rayleigh)
    scattering_ref_um: float = 1.0         # reference wavelength [um]
    observation: str = ""                  # CSV of a measured transit spectrum to compare with (transit only)
    observation_columns: dict = field(default_factory=dict)   # what -> column name, if the names are not recognised
    observation_units: str = ""            # fraction, percent or ppm, if the file does not say
    fit_offset: bool = True                # shift the model so that its mean equals the data's (each instrument separately)
    fit_haze: bool = False                 # fit scattering_factor and scattering_slope to the observation
    remove: tuple = ()                     # molecules to switch off, one at a time, to show their contribution


@dataclass
class Sensitivity:
    """Sensitivity analysis (``exochem sensitivity``, see ``exochem.sensitivity``).

    Finds the reactions to which the abundance of ``species`` at ``pressure_pa`` is most sensitive.  Example::

        sensitivity:
          species: CS2
          pressure_pa: 100     # 1 mbar
          top: 10

    Results: ``<out_dir>/sensitivity/Sensitivity.dat`` and ``sensitivity.png``.
    """

    run_after: bool = False        # run the sensitivity analysis at the end of ``exochem run`` (after convergence)
    species: str = "CS2"           # name as in the species list
    pressure_pa: float = 100.0     # pressure level [Pa] at which the abundance is measured (100 Pa = 1 mbar)
    top: int = 10                  # number of most sensitive reactions to report
    factor: float = 0.1            # perturbation factor for the verification runs (0.1 = rate 10 times lower)
    candidates: int = 30           # reactions shortlisted by the adjoint and re-run
    jobs: int = 1                  # verification runs executed in parallel
    max_hours: float = 3.0         # stop unfinished re-runs after this time (0 = never stop them automatically)


@dataclass
class Pathways:
    """Formation-pathway tracing (``exochem pathways``, see ``exochem.pathways``).  Example::

        pathways:
          species: CS2
          pressure_pa: 100
          follow: [C, S]     # trace the reactants that carry carbon or sulfur

    Results: ``<out_dir>/pathways/Pathways_<species>.txt`` (tree) and ``..._paths.dat`` (every chain with its flux).
    """

    species: str = "CS2"           # species whose formation is traced (name as in the species list)
    pressure_pa: float = 100.0     # pressure level [Pa] at which the rates are taken
    column: bool = False           # use column-integrated rates instead of one pressure level
    follow: tuple = ()             # element symbols, e.g. [C, S]: trace only reactants containing one of them; empty = all reactants
    depth: int = 6                 # maximum number of steps back from the target
    min_fraction: float = 0.02     # branches that pass less than this fraction of the target's production are not traced
    top_edges: int = 3             # largest sources and largest sinks drawn for every species in the figure
    min_share: float = 0.01        # arrows that are below this share for both the product and the precursor are left out
    stop_mixing_ratio: float = 1e-4  # species more abundant than this are reservoirs: the trace stops there
    ignore: tuple = ("H", "H2", "He")  # species never traced as precursors


@dataclass
class TpProfile:
    """Where the temperature-pressure profile comes from.  Example::

        tp_profile:
          source: picaso
          picaso_file: mmw_profile.csv    # pressure [bar], temperature [K], mean molecular weight [g/mol]

    With ``source: picaso`` the file ``<out_dir>/tp.dat`` (height, log10 pressure, temperature) is made from the
    PICASO profile every time the model is set up (also by ``exochem tp``), with heights from hydrostatic balance.
    """

    source: str = "native"         # "native": use <out_dir>/tp.dat as it is; "picaso": make tp.dat from picaso_file
    picaso_file: str = ""          # three columns: pressure [bar], temperature [K], mean molecular weight [g/mol]
    pressure_bottom_pa: float = 0.0   # bottom of the model [Pa], altitude 0; 0 = the highest pressure of the file
    pressure_top_pa: float = 0.0      # top of the model [Pa]; 0 = the lowest pressure of the file
    rows: int = 101                # rows of tp.dat; the model has one layer fewer


@dataclass
class Config:
    name: str = "run"
    planet: Planet = field(default_factory=Planet)
    grid: Grid = field(default_factory=Grid)
    paths: Paths = field(default_factory=Paths)
    transport: Transport = field(default_factory=Transport)
    radiation: Radiation = field(default_factory=Radiation)
    chemistry: Chemistry = field(default_factory=Chemistry)
    solver: Solver = field(default_factory=Solver)
    plots: Plots = field(default_factory=Plots)
    evolution: Evolution = field(default_factory=Evolution)
    sensitivity: Sensitivity = field(default_factory=Sensitivity)
    pathways: Pathways = field(default_factory=Pathways)
    spectrum: Spectrum = field(default_factory=Spectrum)
    tp_profile: TpProfile = field(default_factory=TpProfile)

    # ---- helpers -----------------------------------------------------
    @property
    def root(self) -> Path:
        return Path(self.paths.data_root).expanduser()

    def path(self, rel: str) -> Path:
        """A path of the configuration; relative paths start at ``paths.data_root``, and ``{out_dir}`` stands for ``paths.out_dir``."""
        p = Path(str(rel).replace("{out_dir}", self.paths.out_dir))
        return p if p.is_absolute() else self.root / p

    @property
    def out_dir(self) -> Path:
        return self.path(self.paths.out_dir)

    @property
    def concentration_file(self) -> Path:
        """``<out_dir>/Concentration.dat``, the saved state of a run.  Results written by earlier versions have it
        under the name ``ConcentrationSTD.dat``; that file is used if the new one does not exist."""
        new = self.out_dir / "Concentration.dat"
        old = self.out_dir / "ConcentrationSTD.dat"
        return old if (not new.exists() and old.exists()) else new

    def orbit_summary(self) -> dict:
        """Orbit, insolation and equilibrium temperature of the planet.

        The stellar spectrum file is in W m-2 nm-1 at 1 AU, so its integral is the bolometric flux at 1 AU. Exactly one of
        ``planet.orbit_au``, ``planet.insolation`` and ``planet.t_eq`` may be given (none means 1 AU); the other two
        follow from the spectrum, ``planet.faint_sun`` and, for t_eq, the albedo and heat redistribution.
        """
        p = self.planet
        given = [k for k in ("orbit_au", "insolation", "t_eq") if getattr(p, k) is not None]
        if len(given) > 1:
            raise ValueError(f"planet: give only one of orbit_au, insolation, t_eq (found {', '.join(given)})")
        spec = np.loadtxt(self.path(p.star_spectrum))
        f1au = float(np.trapezoid(spec[:, 1], spec[:, 0])) * p.faint_sun        # W m-2 at 1 AU
        absorbed = p.heat_redistribution * (1.0 - p.albedo)
        if p.insolation is not None:
            flux = p.insolation * S_EARTH
        elif p.t_eq is not None:
            flux = SIGMA_SB * p.t_eq**4 / absorbed
        else:
            flux = f1au / (p.orbit_au if p.orbit_au is not None else 1.0) ** 2
        orbit = (f1au / flux) ** 0.5
        return {"orbit_au": orbit, "insolation": flux / S_EARTH, "flux_w_m2": flux,
                "t_eq": (absorbed * flux / SIGMA_SB) ** 0.25}

    @property
    def orbit_au(self) -> float:
        """Orbital distance [AU] used by the model (see :meth:`orbit_summary`)."""
        p = self.planet
        if p.orbit_au is not None and p.insolation is None and p.t_eq is None:
            return p.orbit_au
        return self.orbit_summary()["orbit_au"]

    # ---- (de)serialisation ------------------------------------------
    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Config":
        return _build(cls, d)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f) or {})

    def to_dict(self) -> dict[str, Any]:
        return _dump(self)

    def to_yaml(self, path: str | Path, minimal: bool = True) -> None:
        """Write the config. ``minimal`` keeps only what differs from the defaults
        (plus the keys every run must state), so the file stays readable."""
        d = self.to_dict()
        if not d["paths"]["species_list"]:                  # state where the species list is (and is edited)
            d["paths"]["species_list"] = "{out_dir}/Species.dat"
        pl = d["planet"]
        if pl["t_eq"] is None and (pl["orbit_au"] is not None or pl["insolation"] is not None):
            try:                                       # state the orbit as an equilibrium temperature
                pl["t_eq"], pl["orbit_au"], pl["insolation"] = float(f"{self.orbit_summary()['t_eq']:.6g}"), None, None
            except (OSError, ValueError):
                pass
        if minimal:
            d = _minimal(d, Config().to_dict(), _ALWAYS, self)
        with open(path, "w") as f:
            defaults = Config().to_dict()
            f.write(f"name: {d['name']}\n")
            for sec, vals in d.items():
                if sec == "name":
                    continue
                f.write(f"\n{sec}:\n")
                for k, v in vals.items():
                    doc = DOC.get(f"{sec}.{k}")
                    if doc:
                        lines = doc.split("\n")
                        lines[-1] += f" (default: {_show(defaults[sec][k])})"
                        f.write("".join(f"  # {line}\n" for line in lines))
                    if isinstance(v, list):               # short lists on one line: [H, CO]
                        f.write(f"  {k}: {yaml.safe_dump(v, default_flow_style=True).strip()}\n")
                    else:
                        f.write(f"  {yaml.safe_dump({k: v}, sort_keys=False, default_flow_style=False).strip()}\n")
                    if sec == "planet" and (k == "insolation" or (k == "heat_redistribution" and "t_eq" in vals)):
                        f.write(self._orbit_comment("insolation" if k == "insolation" else "t_eq"))

    def _orbit_comment(self, key: str) -> str:
        """Commented lines with the other ways of giving the same orbit (written under the live key)."""
        try:
            o = self.orbit_summary()
        except (OSError, ValueError):                  # spectrum not found: nothing to report
            return ""
        alt = {"insolation": f"{o['insolation']:.6g}", "t_eq": f"{o['t_eq']:.0f}"}
        notes = {"insolation": "in S_earth (1361 W/m2)",
                 "t_eq": f"in K, with albedo {self.planet.albedo:g} and heat_redistribution {self.planet.heat_redistribution:g}"}
        return "".join(f"  # {k}: {alt[k]}     ({notes[k]}; the same orbit)\n"
                       for k in ("insolation", "t_eq") if k != key)


def _show(v) -> str:
    if isinstance(v, (list, tuple)):
        return ", ".join(map(str, v)) if v else "none"
    if isinstance(v, bool):
        return str(v).lower()
    return "none" if v in ("", None) else f"{v:g}" if isinstance(v, float) else str(v)


# One-line explanation of every setting; written above each key in generated YAML files.
DOC = {
    # planet
    "planet.mass_kg": "Planet mass [kg]; sets the surface gravity.",
    "planet.radius_m": "Planet radius [m] (the radius at the bottom of the grid).",
    "planet.orbit_au": "Orbital distance [AU]; scales the stellar flux by 1/orbit^2. Prefer t_eq or insolation; generated files state the orbit as t_eq.",
    "planet.insolation": "Bolometric flux at the planet in units of the solar constant at Earth (1361 W/m2); the orbit follows from the star_spectrum.\nGive at most one of t_eq, insolation and orbit_au (none given: 1 AU).",
    "planet.t_eq": "Equilibrium temperature [K]; the orbit follows from the star_spectrum, albedo and heat_redistribution.\nGive at most one of t_eq, insolation and orbit_au (none given: 1 AU).",
    "planet.albedo": "Bond albedo, only used to convert t_eq into a flux.",
    "planet.heat_redistribution": "f in T_eq = (f (1 - albedo) F / sigma)^(1/4): 0.25 = heat spread over the whole planet, 0.5 = dayside only, 2/3 = no redistribution.",
    "planet.star_spectrum": "Stellar spectrum file (wavelength [nm], flux at 1 AU), relative to paths.data_root.",
    "planet.zenith_angle": "Mean stellar zenith angle [degrees]; the direct beam is attenuated along 1/cos(zenith_angle).",
    "planet.tidelock": "true: full stellar flux (tidally locked, permanent day); false: flux halved (rotating planet, day-night average).",
    "planet.faint_sun": "Multiplier on the stellar flux at all wavelengths.",
    "planet.uv_multiply": "true: boost the UV flux with the three multipliers below.",
    "planet.fuv_mult": "UV boost below 200 nm (only if uv_multiply is true).",
    "planet.muv_mult": "UV boost 200-300 nm (only if uv_multiply is true).",
    "planet.nuv_mult": "UV boost 300-400 nm (only if uv_multiply is true).",
    # grid
    "grid.zbin": "Number of layers. 0 (default) = the rows of <out_dir>/tp.dat minus 1.",
    # paths
    "paths.data_root": "Directory holding Library/ and Condition/; every relative path below is relative to it.",
    "paths.species_list": "Species list: name, class (X solved, C constant, F fast), mass, initial mixing ratio, boundary conditions.\nIf the file exists it is used as it is, so you can edit it (for example make a species that stops convergence constant, C).\nIf it does not exist it is written from the species of the RMG YAML, the manual YAML and the photolysis reactions:\nevery species solved (X), lower boundary held at thermochemical equilibrium. Empty or {out_dir}/Species.dat = the species list of this run's output directory (follows out_dir if you change it).",
    "paths.rmg_yaml": "RMG-generated mechanism in Cantera YAML format (species thermo and reactions; the rates are used as they are).",
    "paths.rmg_species": "Adjacency lists of the RMG species (one block per species, labelled as in the YAML). Species are identified by their molecular graph.",
    "paths.manual_yaml": "Extra species and reactions in the same YAML format (optional); an RMG species of the same molecule takes precedence.",
    "paths.manual_species": "Adjacency lists of the species in the manual YAML.",
    "paths.rmg_transport": "Chemkin tran.dat (Lennard-Jones diameter and well depth) of the RMG species. Used by `exochem check-collisions`; matched by species name, ignoring RMG's (number) suffix.",
    "paths.manual_transport": "Chemkin tran.dat of the manual-YAML species; used for species the RMG file does not cover.",
    "paths.photolysis_dir": "Directory with photolysis_reactions.dat, photolysis_species.txt (adjacency lists) and photolysis_thermo.dat; thermo here is used only for species the YAMLs do not cover.",
    "paths.henry_file": "Henry's-law constants, only needed when transport.rain_factor > 0.",
    "paths.photo_dir": "Photolysis cross sections and quantum yields.",
    "paths.opacity_dir": "Gas opacity and collision-induced-absorption tables.",
    "paths.out_dir": "Output directory; it must also contain tp.dat (and atom.dat for IMODE 0).",
    "paths.restart_file": "IMODE 2 input; empty = <out_dir>/Concentration.dat.",
    # transport
    "transport.kzz": "Eddy diffusion coefficient Kzz [cm2/s], uniform with altitude. Ignored if kzz_file is set.",
    "transport.kzz_file": "Optional Kzz profile: a text file with two columns, altitude [km] and Kzz [cm2/s], interpolated linearly to the layer edges\n(constant beyond the first and last row). When given, it replaces the uniform kzz.",
    "transport.escape": "Species that escape out of the top at the diffusion-limited rate, e.g. [H, H2]. Empty (default): the top is closed.",
    "transport.mdiff_h2_f": "Multiplier on the H2 diffusion-limited escape rate.",
    "transport.rain_factor": "Rainout scaling (0 = no rainout).",
    "transport.cloud_density": "Cloud water density for rainout [g/m3].",
    "transport.aerosol_size": "Condensed particle diameter [m]; sets how fast supersaturated gas condenses.",
    "transport.saturation_reduction": "Multiplier on the water saturation vapour pressure.",
    "transport.h2so4_radius": "Radius [m] of the sulfuric acid droplets that H2SO4 condenses into and evaporates from; their acid concentration follows the local humidity.  0: no droplets, H2SO4 above saturation over 75 wt% acid is just removed.",
    "transport.particle_rainout_days": "Lifetime [days] of the droplets where rain removes them: from the ground to the top of the lowest region where water condenses (Earth: about 4).  0: no rain.",
    "transport.h2o_condensation": "true: remove H2O wherever it exceeds its saturation density.",
    "transport.nh3_condensation": "true: remove NH3 wherever it exceeds its saturation density.",
    "transport.s8_condensation": "true: remove S8 wherever it exceeds its saturation density.",
    "transport.h2so4_condensation": "true: H2SO4 condenses, into droplets (h2so4_radius above 0) or by removal (h2so4_radius 0); false: it stays a gas.",
    "transport.nh4sh_condensation": "true: remove NH3 and H2S as NH4SH solid wherever n(NH3) n(H2S) exceeds its equilibrium value (cold, deep clouds of giant planets).",
    "transport.dynamic_composition": "true: update the mean molecular weight, H/H2 diffusion and escape every step from the current composition; false: freeze them at the initial composition (C behaviour).",
    # radiation
    "radiation.nlambda": "Number of wavelength points (log-spaced).",
    "radiation.lambda_low": "Shortest wavelength [m].",
    "radiation.lambda_high": "Longest wavelength [m].",
    "radiation.wave_max": "Longest wavelength [nm] used for the UV-visible radiative transfer and photolysis.",
    "radiation.psurf_ab": "Surface reflectivity for UV-visible light (0 = fully absorbing).",
    "radiation.psurf_em": "Surface emissivity at long wavelengths (>3000 nm).",
    "radiation.delta_adjust": "true: delta-Eddington scaling of the two-stream scattering.",
    "radiation.tau_threshold": "Optical depth per sub-layer used when refining thick layers for the two-stream solver.",
    "radiation.tau_max": "Optical depth above which the surface reflection is switched off.",
    "radiation.diffuse": "true: include the scattered (diffuse) light from the two-stream calculation; false: direct beam only.",
    "radiation.tdep_max": "Highest temperature [K] used for temperature-dependent cross sections (temperature is clipped).",
    "radiation.tdep_min": "Lowest temperature [K] used for temperature-dependent cross sections.",
    "radiation.update_every": "Recompute the photolysis rates every N time steps.",
    # chemistry
    "chemistry.threebody": "Multiplier on the three-body (M) reaction rates.",
    "chemistry.collision_limit": "(default: true) Treat thermal reactions whose rate exceeds the collision rate (Lennard-Jones; needs paths.rmg_transport / manual_transport). A direction above the limit at the lowest temperature of the model (barrierless reactions) gets k = k_coll(T) * min(1, k(T_max)/k_coll(T_max)) at every layer: its highest-temperature rate is kept, the curve is parallel to the collision rate, and it equals the collision rate where even the highest-temperature rate is above it. The other direction follows from detailed balance. Directions above the limit only at the highest temperature are left unchanged. `exochem check-collisions` lists what is affected.",
    # solver
    "solver.imode": "Starting composition:\n0 = chemical equilibrium (needs atom.dat in out_dir),\n1 = the Initial Mixing Ratio column of the species list, the same at every layer,\n2 = restart from a Concentration.dat file (paths.restart_file, default <out_dir>/Concentration.dat).",
    "solver.nmax": "Maximum number of iterations.",
    "solver.tol": "Convergence tolerance: stop when max |dn/dt|/n [1/s] (top 8 layers excluded) falls below this.",
    "solver.tstep_init": "First time step [s].",
    "solver.tstep_max": "Largest allowed time step [s].",
    "solver.tstep_min": "Smallest allowed time step [s].",
    "solver.tspeed": "Largest time step as a multiple of the diffusion time across one layer.",
    "solver.tmax_total": "Stop when the accumulated model time [s] exceeds this.",
    "solver.minnum": "Floor on the density [cm-3] in the relative-change criterion, so near-empty species do not limit the step.",
    "solver.minmix": "The same floor as a mixing ratio, scaled by each layer's density; the larger of the two applies. "
                     "Species below it are not accurately solved.  0 = off.",
    "solver.write_equilibrium": "IMODE 0 only: save the chemical-equilibrium starting composition as Concentration_eq.dat in out_dir (same format as Concentration.dat, so it can be a restart file or a plots.compare_to reference).",
    "solver.nprint": "Write Concentration.dat and Convergence.dat every N iterations.",
    # evolution
    "evolution.species": "Species whose column density [cm-2] is recorded over time and plotted in one figure (evolution.png), as a list of names\nas in the species list (CH4, H2O; not CH_4). Example: [CH4, CO, H2O].",
    "evolution.pressure_pa": "Optional. By default only the total column density (whole atmosphere) is plotted. Add pressures [Pa] to get an extra panel\neach with the column above that pressure (top of the atmosphere down to it), e.g. [100, 10000]. 100 Pa = 1 mbar.",
    "plots.y_from_tp": "true: the pressure axis of the profile figures spans the pressure range of tp.dat (bottom to top of the model).\nfalse: fixed limits of the MATLAB scripts (about 0.1 Pa to 1e7 Pa; 1e-3 to 1e4 mbar for the radicals figure).",
    "pathways.species": "Species whose formation pathways are traced (name as in the species list), or a list such as [O2, SO].",
    "pathways.pressure_pa": "Pressure level [Pa] at which the reaction rates are taken (interpolated in log pressure between the two nearest layers); 100 Pa = 1 mbar.",
    "pathways.column": "true: use rates integrated over the whole column [cm-2 s-1] instead of one pressure level.",
    "pathways.follow": "Element symbols to follow, e.g. [C, S] for CS2. Only reactants that contain at least one of them are traced; the arrows are coloured by\nthe element they carry (C only, S only, or both). One element gives one chain per branch (S + CS -> CS2 continues through CS for carbon).\nEmpty: every reactant is traced.",
    "pathways.depth": "Maximum number of steps traced back from the target species.",
    "pathways.min_fraction": "A branch is not traced further if it passes less than this fraction of the target's production (path flux = product of branching ratios).",
    "pathways.min_share": "Flow diagram: leave out an arrow when it is below this fraction of both the production of the species it makes and the loss of the species it removes (declutters negligible reactions).",
    "pathways.top_edges": "Flow diagram: every traced species shows its this-many largest source reactions and largest sink reactions; the table below the figure lists exactly these. The text output keeps every traced reaction.",
    "pathways.stop_mixing_ratio": "Species more abundant than this (mixing ratio at the chosen pressure) are reservoirs (CH4, CO, H2S, ...): the trace stops there.",
    "tp_profile.source": "Where the temperature-pressure profile comes from.\nnative (default): use <out_dir>/tp.dat as it is.\npicaso: make <out_dir>/tp.dat from `picaso_file` every time the model is set up (the old tp.dat is overwritten).",
    "tp_profile.picaso_file": "PICASO profile, used when source is picaso: a CSV with three columns, pressure [bar], temperature [K] and mean molecular weight [g/mol] (like mmw_profile.csv from the PICASO notebook; a header line is fine). A relative path is looked up in out_dir, then in data_root.",
    "tp_profile.pressure_bottom_pa": "Bottom of the model [Pa], where the altitude is 0 km. 0 (default) = the highest pressure of the PICASO file. Heights follow from hydrostatic balance with the planet's mass and radius (gravity falls off with height). Where the model reaches beyond the file, its end values are kept.",
    "tp_profile.pressure_top_pa": "Top of the model [Pa]. 0 (default) = the lowest pressure of the PICASO file. Above the file's top the temperature and mean molecular weight are held at the top values.",
    "tp_profile.rows": "Rows of tp.dat, uniform in height. The model has one layer fewer (grid.zbin = 0).",
    "pathways.ignore": "Species that are never traced as precursors (abundant reaction partners such as H and H2).",
    "sensitivity.run_after": "true: after `exochem run` has converged, run the sensitivity analysis on the result (same as `exochem sensitivity`, starting from the converged state).\nfalse: only when you call `exochem sensitivity` yourself.",
    "sensitivity.species": "Species whose abundance is analysed (name as in the species list), or a list such as [O2, SO]: each is analysed in turn\nand its files carry its name.",
    "sensitivity.pressure_pa": "Pressure level [Pa] where the mixing ratio is measured (interpolated in log pressure); 100 Pa = 1 mbar, 10 Pa = 0.1 mbar.",
    "sensitivity.top": "Number of most sensitive reactions to report (ranked by |S|, S = d ln[species] / d ln k, the normalized sensitivity coefficient).",
    "sensitivity.factor": "Each shortlisted reaction is re-run to steady state with its rate coefficient multiplied by this, and ranked by S = ln(X_new/X_base)/ln(factor): 0.1 divides the rate coefficient by 10.",
    "sensitivity.candidates": "Number of reactions that are re-run (shortlisted by a quick adjoint estimate); the top reactions are then picked from these.\nA large perturbation can matter for a reaction the local ranking puts lower, so use more candidates than `top`. One steady-state run each.",
    "sensitivity.jobs": "Number of re-runs executed in parallel (separate processes).",
    "sensitivity.max_hours": "Re-runs still going after this many hours are stopped (the last one or two also when they take much longer than the rest)\nand listed as unfinished in sensitivity/pending.txt. 0: never stop them automatically.",
    "evolution.every": "Record every N iterations (0 = off). The first iteration is always recorded; results go to <out_dir>/Evolution.dat.",
    # plots
    "spectrum.kinds": "Spectra to calculate with PLATON: transit (transmission spectrum), eclipse (emission, secondary-eclipse depth), or both.\nRun with: exochem spectrum config.yaml (after the model has finished). Results: Spectrum_<kind>.dat and plots/spectrum.png in out_dir.",
    "spectrum.star_radius_rsun": "Radius of the star [solar radii]. Required for the spectrum.",
    "spectrum.t_star": "Effective temperature of the star [K]. Required for the spectrum.",
    "spectrum.platon_python": "Python interpreter of the environment where PLATON is installed (PLATON is GPL-3.0 and is only called, not included),\ne.g. ~/miniforge3/envs/platon/bin/python. Empty = the Python that runs exochem, which then needs PLATON itself.",
    "spectrum.mass_kg": "Planet mass given to PLATON [kg]. 0 = planet.mass_kg. Set it when the measured mass differs from the one the model used.",
    "spectrum.radius_1bar_m": "Planet radius at 1 bar given to PLATON [m] (the radius PLATON calls the reference radius). 0 (default) = planet.radius_m, used as it is.",
    "spectrum.scattering_factor": "PLATON scattering (haze) strength: the cross section is this factor times the H2 Rayleigh cross section at scattering_ref_um. 1 = plain Rayleigh; 0 switches scattering off.",
    "spectrum.scattering_slope": "How the scattering cross section falls with wavelength, ~ wavelength^-slope. 4 = Rayleigh; smaller values are flatter (larger particles).",
    "spectrum.scattering_ref_um": "Wavelength [um] at which scattering_factor is defined.",
    "spectrum.observation": "File with a measured transmission spectrum to compare with. The model is computed in exactly its wavelength bins. Common column names are recognised (see docs/spectrum.md). Results: Spectrum_compare.dat and plots/spectrum_compare.png.",
    "spectrum.observation_columns": "Only for column names that are not recognised: what each column is, e.g. {wavelength: lam, bin_low: lmin, bin_high: lmax, depth: tdepth, error: sig}. Entries: wavelength, half_width, full_width, bin_low, bin_high, depth, rp_rs, error, error_low, error_high, instrument.",
    "spectrum.observation_units": "Unit of the depth and its errors: fraction, percent or ppm. Only needed if the file does not state it, e.g. as depth_ppm or depth (%).",
    "spectrum.fit_offset": "true: add one constant to the model, for each instrument in the data, so that its mean over that instrument's points equals the mean of the data (the reference radius is uncertain, and instruments differ in their zero point). The offsets are reported. false: compare as calculated.",
    "spectrum.fit_haze": "true: fit scattering_factor and scattering_slope to the observation (their values above are then ignored). Takes many PLATON runs. The fitted values are written in Spectrum_compare.dat. Whenever there is a haze (fitted, or set above), a clear-atmosphere version is written too (Spectrum_compare_clear.dat, plots/spectrum_compare_clear.png).",
    "spectrum.remove": "Molecules to switch off one at a time, e.g. [CO2, CH4, H2O], to show how much each contributes to the spectrum (drawn as extra curves).",
    "spectrum.resolution": "Resolving power (wavelength / bin width) of the spectrum files and figure; PLATON's own grid is much finer.",
    "plots.structures": "true: draw the molecular structure of every species of the model into Species_structures.pdf in the output directory at the start of each run\n(a dot is an unpaired electron; hydrogens are written in the atom label).\nThe same file can be written without running: exochem structures config.yaml.",
    "plots.every": "Redraw the monitoring figures every N iterations (0 = off); also at the end.",
    "plots.dpi": "Resolution of every PNG figure in dots per inch. Higher is sharper but slower to draw and larger on disk; 150 is fine for quick looks during a run.",
    "plots.figures": "Which figures to draw (major, organics, nitrogen, sulfur, radicals, minor, elements, tp_profile, rates, evolution); empty = all. The old names main and high_std are still accepted.",
    "plots.compare_to": "Concentration.dat drawn as dashed lines, labelled 'reference'; empty = the state at the start of this run (labelled 'initial').",
    "plots.rate_species": "Species whose production/loss budget is drawn (like checkrate_jeehyun.m); one rates_<species>.png per entry.\nGive a list of species names exactly as in the species list (CO, H2O; not H_2O).\nEach figure shows source and sink versus pressure, the 12 largest reactions, and their share of the local turnover.\nExample: rate_species: [H, CO]. Unknown names are skipped with a warning.",
    "plots.rate_transport": "true: include vertical transport (diffusion, escape, boundary fluxes) as one more term of the budget\n(dotted line, labelled 'transport (net)'); the total source and sink then include it, so they match at steady state.\nfalse: chemistry only.",
}


_ALWAYS = {
    ("planet", "mass_kg"), ("planet", "radius_m"),
    ("planet", "star_spectrum"),
    ("paths", "data_root"), ("paths", "species_list"),
    ("paths", "rmg_yaml"), ("paths", "rmg_species"), ("paths", "manual_yaml"), ("paths", "manual_species"),
    ("paths", "rmg_transport"), ("paths", "manual_transport"),
    ("paths", "photo_dir"), ("paths", "opacity_dir"), ("paths", "out_dir"),
    ("transport", "kzz"), ("transport", "kzz_file"),
    ("solver", "imode"), ("solver", "tol"),
    ("plots", "every"), ("plots", "dpi"), ("plots", "y_from_tp"), ("plots", "rate_species"), ("plots", "rate_transport"), ("plots", "structures"),
    ("spectrum", "kinds"), ("spectrum", "star_radius_rsun"), ("spectrum", "t_star"), ("spectrum", "platon_python"), ("spectrum", "observation"),
    ("spectrum", "observation_columns"), ("spectrum", "observation_units"),
    ("spectrum", "fit_haze"), ("spectrum", "remove"),
    ("evolution", "species"), ("evolution", "pressure_pa"), ("evolution", "every"),
    ("tp_profile", "source"), ("tp_profile", "picaso_file"), ("tp_profile", "pressure_bottom_pa"),
    ("tp_profile", "pressure_top_pa"), ("tp_profile", "rows"),
    ("pathways", "species"), ("pathways", "pressure_pa"), ("pathways", "column"), ("pathways", "follow"),
    ("pathways", "depth"), ("pathways", "top_edges"), ("pathways", "min_share"),
    ("sensitivity", "run_after"), ("sensitivity", "species"), ("sensitivity", "pressure_pa"), ("sensitivity", "top"),
    ("sensitivity", "factor"), ("sensitivity", "candidates"), ("sensitivity", "jobs"), ("sensitivity", "max_hours"),
}


def _minimal(d, default, always, cfg):
    out = {"name": d["name"]}
    for sec, vals in d.items():
        if sec == "name":
            continue
        keep = {}
        for k, v in vals.items():
            if sec == "planet" and k in ("fuv_mult", "muv_mult", "nuv_mult") and not cfg.planet.uv_multiply:
                continue
            if sec == "planet" and k in ("albedo", "heat_redistribution") and d["planet"]["t_eq"] is None:
                continue
            if sec == "planet" and k in ("albedo", "heat_redistribution") and d["planet"]["t_eq"] is not None:
                keep[k] = v                            # always state it next to t_eq
                continue
            if (sec, k) in always or v != default[sec][k]:
                keep[k] = v
        if keep:
            out[sec] = keep
    pl = out.setdefault("planet", {})
    if all(pl.get(k) is None for k in ("orbit_au", "insolation", "t_eq")):
        try:
            pl["t_eq"] = float(f"{cfg.orbit_summary()['t_eq']:.6g}")     # always state where the planet is
            pl["albedo"], pl["heat_redistribution"] = cfg.planet.albedo, cfg.planet.heat_redistribution
        except (OSError, ValueError):
            pl["orbit_au"] = cfg.planet.orbit_au if cfg.planet.orbit_au is not None else 1.0
    return out


# settings that no longer exist; files that still have them load as before
RETIRED = {("Sensitivity", "verify")}    # the shortlisted reactions are always re-run


def _number(val, kind: str):
    """YAML reads an exponent without a sign (1.06e5) as text: turn it into the number a numeric setting expects."""
    if not isinstance(val, str) or "str" in kind or not ("float" in kind or "int" in kind):
        return val
    try:
        x = float(val)
    except ValueError:
        return val
    if "float" in kind:
        return x
    return int(x) if x.is_integer() else val


def _build(cls, d):
    if cls.__name__ == "Planet" and "thetaref" in d:        # older files give the angle in radians
        if "zenith_angle" in d:
            raise KeyError("Give planet.zenith_angle (degrees) or the older thetaref (radians), not both")
        d = dict(d)
        d["zenith_angle"] = math.degrees(float(d.pop("thetaref")))
    kwargs = {}
    known = {f.name: f for f in fields(cls)}
    for key, val in d.items():
        if (cls.__name__, key) in RETIRED:
            continue
        if key not in known:
            raise KeyError(f"Unknown config key '{key}' for {cls.__name__}")
        factory = known[key].default_factory
        default = factory() if factory is not MISSING else None
        if is_dataclass(default) and isinstance(val, dict):
            kwargs[key] = _build(type(default), val)
        elif isinstance(val, list):
            kwargs[key] = tuple(val)
        else:
            kwargs[key] = _number(val, str(known[key].type))
    return cls(**kwargs)


def _dump(obj):
    if is_dataclass(obj):
        return {f.name: _dump(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, tuple):
        return list(obj)
    return obj
