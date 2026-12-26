"""Command line interface: ``exochem run|plots|sensitivity|pathways|check|check-collisions|structures|spectrum|export-species|write-config``."""
from __future__ import annotations

import argparse
import sys

from .config import Config


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="exochem", description="ExoChem 1-D photochemical kinetics model")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a model to steady state")
    r.add_argument("config")
    r.add_argument("--imode", type=int, choices=(0, 1, 2), help="0: chemical equilibrium, 1: species-list mixing ratios, 2: restart from file")
    r.add_argument("--nmax", type=int, help="maximum number of iterations (overrides config)")
    r.add_argument("--out", help="output directory (overrides config)")
    r.add_argument("--no-write", action="store_true")

    g = sub.add_parser("plots", help="draw the monitoring figures for an existing Concentration.dat")
    g.add_argument("config")
    g.add_argument("--species", help="comma-separated species for the reaction-budget figure (names or numbers)")
    g.add_argument("--compare", help="Concentration.dat to draw dashed")
    g.add_argument("--transport", action="store_true", help="include vertical transport in the reaction budget")

    s = sub.add_parser("sensitivity", help="find the reactions the abundance of one species at one pressure is most sensitive to")
    s.add_argument("config")
    s.add_argument("--species", help="target species (overrides sensitivity.species)")
    s.add_argument("--pressure", type=float, help="target pressure [Pa] (overrides sensitivity.pressure_pa)")
    s.add_argument("--top", type=int, help="number of reactions to report")
    s.add_argument("--verify", action="store_true", help="re-run the top reactions with k x sensitivity.factor")
    s.add_argument("--factor", type=float, help="perturbation factor of the verification runs (overrides sensitivity.factor)")
    s.add_argument("--candidates", type=int, help="number of reactions re-run with --verify (overrides sensitivity.candidates)")
    s.add_argument("--jobs", type=int, help="parallel verification runs")
    s.add_argument("--imode", type=int, choices=(0, 1, 2), help="starting composition of the baseline run (2 = restart from a converged run)")

    w = sub.add_parser("pathways", help="trace the formation pathways of a species from a converged Concentration.dat")
    w.add_argument("config")
    w.add_argument("--species", help="species to trace (overrides pathways.species)")
    w.add_argument("--pressure", type=float, help="pressure level [Pa] (overrides pathways.pressure_pa)")
    w.add_argument("--column", action="store_true", help="use column-integrated rates")
    w.add_argument("--follow", help="element(s) to follow, e.g. C or C,S (overrides pathways.follow)")
    w.add_argument("--depth", type=int, help="maximum number of steps back")
    w.add_argument("--top-edges", type=int, help="largest sources and largest sinks drawn for each species in the figure (default 3)")
    w.add_argument("--min-fraction", type=float, help="smallest branch (fraction of the production) that is traced")

    t = sub.add_parser("tp", help="write tp.dat from a PICASO temperature-pressure profile (hydrostatic heights)")
    t.add_argument("config")
    t.add_argument("--picaso", help="PICASO file: pressure [bar], temperature [K], mmw [g/mol] (overrides tp_profile.picaso_file)")
    t.add_argument("--pbottom", type=float, help="bottom pressure [Pa]")
    t.add_argument("--ptop", type=float, help="top pressure [Pa]")
    t.add_argument("--rows", type=int, help="rows of tp.dat")
    t.add_argument("--overwrite", action="store_true", help="replace an existing tp.dat (kept as tp.dat.old)")

    c = sub.add_parser("check", help="load a configuration and report what would be run")
    c.add_argument("config")

    sp = sub.add_parser("spectrum", help="transmission/emission spectrum of a finished model, calculated with PLATON")
    sp.add_argument("config")
    sp.add_argument("--star-radius", type=float, help="stellar radius [solar radii] (overrides spectrum.star_radius_rsun)")
    sp.add_argument("--t-star", type=float, help="stellar temperature [K] (overrides spectrum.t_star)")
    sp.add_argument("--platon-python", help="Python interpreter that has PLATON (overrides spectrum.platon_python)")
    sp.add_argument("--kinds", help="transit, eclipse or transit,eclipse (overrides spectrum.kinds)")

    d = sub.add_parser("structures", help="draw the molecular structure of every species of the model into a PDF")
    d.add_argument("config")
    d.add_argument("-o", "--output", help="PDF file (default: Species_structures.pdf in the output directory)")

    x = sub.add_parser("export-species", help="write the adjacency lists of the species list (input of tools/make_transport.py)")
    x.add_argument("config")
    x.add_argument("-o", "--output", default="species_adjacency.txt")

    k = sub.add_parser("check-collisions", help="test whether thermal reactions exceed the collision limit at the model's T-P range")
    k.add_argument("config")
    k.add_argument("--transport", help="transport file (default: transport.txt next to the RMG YAML)")
    k.add_argument("--tmin", type=float, help="minimum temperature [K] (default: from tp.dat)")
    k.add_argument("--tmax", type=float, help="maximum temperature [K] (default: from tp.dat)")
    k.add_argument("--pmin", type=float, help="minimum pressure [Pa] (default: from tp.dat)")
    k.add_argument("--pmax", type=float, help="maximum pressure [Pa] (default: from tp.dat)")
    k.add_argument("-o", "--output", help="report file (default: CollisionLimit.txt in the output directory)")

    w2 = sub.add_parser("write-config", help="write a commented YAML file with every setting and its default")
    w2.add_argument("output")
    w2.add_argument("--from", dest="source", help="start from this configuration instead of the defaults")
    w2.add_argument("--short", action="store_true", help="keep only the settings that differ from the defaults")

    a = ap.parse_args(argv)
    if a.cmd == "write-config":
        cfg0 = Config.from_yaml(a.source) if a.source else Config()
        cfg0.to_yaml(a.output, minimal=a.short)
        print("wrote", a.output)
        return 0

    cfg = Config.from_yaml(a.config)
    if a.cmd == "spectrum":
        from .spectrum import run_spectrum
        if a.kinds:
            cfg.spectrum.kinds = tuple(k.strip() for k in a.kinds.split(","))
        run_spectrum(cfg, a.star_radius, a.t_star, a.platon_python)
        return 0
    if a.cmd == "structures":
        from .model import Model
        from .structures import write_model_structures
        print("wrote", write_model_structures(Model(cfg), a.output or cfg.out_dir / "Species_structures.pdf"))
        return 0
    if a.cmd == "check":
        from .model import Model
        m = Model(cfg)
        print(f"{cfg.name}: {m.atm.nlayer} layers, {m.nx} solved / {len(m.ic)} constant / {len(m.if_)} fast species, "
              f"{m.network.n_thermal} thermal + {m.network.n_photo} photolysis reactions")
        o = cfg.orbit_summary()
        print(f"orbit {o['orbit_au']:.4f} AU, insolation {o['insolation']:.3f} S_earth ({o['flux_w_m2']:.0f} W/m2), "
              f"T_eq {o['t_eq']:.0f} K (albedo {cfg.planet.albedo:g}, redistribution {cfg.planet.heat_redistribution:g})")
        print(f"T = {m.atm.tl[0]:.0f}-{m.atm.tl[-1]:.0f} K, P = {m.atm.pl[0]:.3g}-{m.atm.pl[-1]:.3g} Pa, g = {m.atm.gravity:.2f} m/s2")
        return 0

    if a.cmd in ("export-species", "check-collisions"):
        from .collision_check import export_species, run_collision_check
        if a.cmd == "export-species":
            print("wrote", export_species(cfg, a.output))
        else:
            run_collision_check(cfg, transport=a.transport, tmin=a.tmin, tmax=a.tmax, pmin=a.pmin, pmax=a.pmax,
                                output=a.output)
        return 0

    if a.cmd == "pathways":
        from .pathways import run_pathways
        run_pathways(cfg, species=a.species, pressure_pa=a.pressure, column=True if a.column else None,
                     follow=a.follow, depth=a.depth, min_fraction=a.min_fraction, top_edges=a.top_edges)
        return 0

    if a.cmd == "tp":
        from .tpprofile import run_tp
        run_tp(cfg, picaso_file=a.picaso, p_bottom=a.pbottom, p_top=a.ptop, rows=a.rows,
               overwrite=a.overwrite)
        return 0

    if a.cmd == "sensitivity":
        from .sensitivity import run_sensitivity
        if a.imode is not None:
            cfg.solver.imode = a.imode
        else:
            from .sensitivity import has_converged_result
            if cfg.solver.imode != 2 and has_converged_result(cfg):      # start from the converged result: skips the baseline run
                cfg.solver.imode = 2
                print("[sensitivity] starting from the converged result in the output directory (imode 2); "
                      "pass --imode 0 to start from equilibrium instead")
        if a.factor is not None:
            cfg.sensitivity.factor = a.factor
        run_sensitivity(cfg, species=a.species, pressure_pa=a.pressure, top=a.top,
                        verify=True if a.verify else None, jobs=a.jobs, candidates=a.candidates)
        return 0

    if a.cmd == "plots":
        from .driver import draw_saved
        if a.species:
            cfg.plots.rate_species = tuple(s.strip() for s in a.species.split(","))
        if a.compare:
            cfg.plots.compare_to = a.compare
        if a.transport:
            cfg.plots.rate_transport = True
        print("figures written to", draw_saved(cfg))
        return 0

    if a.imode is not None:
        cfg.solver.imode = a.imode
    if a.out:
        cfg.paths.out_dir = a.out
    if a.no_write:
        return _run(cfg, a)
    from .io.runlog import run_log
    with run_log(cfg.out_dir / "run.log"):
        return _run(cfg, a)


def _run(cfg: Config, a) -> int:
    """The ``run`` command."""
    from .driver import run_config
    _, res, _ = run_config(cfg, nmax=a.nmax, write=not a.no_write)
    if cfg.sensitivity.run_after:
        if a.no_write or not res.converged:
            print("[exochem] sensitivity.run_after skipped: it needs a converged run that was written to disk")
        else:
            import copy
            from .sensitivity import run_sensitivity
            c2 = copy.deepcopy(cfg)                     # start from the state just written: converges at once
            c2.solver.imode = 2
            c2.paths.restart_file = str(cfg.out_dir / "Concentration.dat")
            c2.plots.every = 0
            c2.evolution.every = 0
            run_sensitivity(c2)
    return 0 if res.converged or a.nmax else 1


if __name__ == "__main__":
    sys.exit(main())
