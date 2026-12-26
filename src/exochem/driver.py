"""High-level entry point: configuration in, converged atmosphere out."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import jax.numpy as jnp
import numpy as np

from . import simulate
from .config import Config
from .io import output
from .model import Model, State


def run_config(cfg: Config, nmax: Optional[int] = None, write: bool = True, verbose: bool = True,
               rate_scale: Optional[dict] = None):
    """Build the model, run to steady state, write results; returns ``(model, result, J)``."""
    log = print if verbose else (lambda *a, **k: None)
    t0 = time.time()
    model = Model(cfg, rate_scale=rate_scale)
    log(f"[exochem] {cfg.name}: {model.nx} solved species, {model.network.n_thermal} thermal + "
        f"{model.network.n_photo} photolysis reactions, {model.atm.nlayer} layers")
    orb = cfg.orbit_summary()
    log(f"[exochem] orbit {orb['orbit_au']:.4f} AU, insolation {orb['insolation']:.3f} S_earth "
        f"({orb['flux_w_m2']:.0f} W/m2), T_eq {orb['t_eq']:.0f} K (albedo {cfg.planet.albedo:g}, "
        f"redistribution {cfg.planet.heat_redistribution:g})")
    state = model.initial_state()
    log(f"[exochem] initial composition from IMODE {cfg.solver.imode} ({time.time() - t0:.1f}s)")
    photo = model.photolysis()
    log(f"[exochem] radiative transfer: {photo.st.nuv} wavelengths, {len(photo.st.gas_col)} opacity gases, "
        f"{len(photo.st.cia_a)} CIA pairs")

    every = max(1, cfg.radiation.update_every)
    cache = {"J": None, "k": 0}

    def photolysis(st: State):
        if cache["J"] is None or cache["k"] % every == 0:
            cache["J"] = jnp.asarray(photo.rates(model.full_density(st)))
        cache["k"] += 1
        return cache["J"]

    out = cfg.out_dir
    out.mkdir(parents=True, exist_ok=True)

    if write and model.network.collision_log:                  # which reactions the collision-limit treatment changed
        try:
            from .collision_check import plot_corrections, write_corrections
            from .chemistry.collision import CASE_NAME
            clog = model.network.collision_log
            write_corrections(clog, out / "CollisionCorrections.txt")
            plot_corrections(clog, out / "CollisionCorrections.png", dpi=cfg.plots.dpi)
            by = ", ".join(f"{sum(1 for x in clog if x.case == c)} {CASE_NAME[c]}" for c in CASE_NAME
                           if any(x.case == c for x in clog))
            log(f"[exochem] collision limit: {by} reaction directions; list in {out / 'CollisionCorrections.txt'}")
        except Exception as e:  # noqa: BLE001
            log(f"[exochem] collision corrections not written ({type(e).__name__}: {e}); continuing")

    if write and cfg.plots.structures:
        try:                                            # a drawing problem must never stop a run
            from .structures import write_model_structures
            write_model_structures(model, out / "Species_structures.pdf")
        except Exception as e:  # noqa: BLE001
            log(f"[exochem] species structures not drawn ({type(e).__name__}: {e}); continuing")

    if write and cfg.solver.imode == 0 and cfg.solver.write_equilibrium:
        output.write_state(model, state, out / "Concentration_eq.dat")
    if write:
        output.write_chemical_rate(model, model.full_density(state), np.asarray(photo.rates(model.full_density(state))),
                                   out / "ChemicalRate0.dat")

    recorder = None
    if cfg.evolution.every > 0 and cfg.evolution.species:
        from .evolution import Recorder
        recorder = Recorder(model, cfg.evolution.species, cfg.evolution.pressure_pa)
        recorder.record(0, 0.0, model.full_density(state))

    monitor = None
    if write and cfg.plots.every > 0:
        from .plotting import monitor_from_config
        monitor = monitor_from_config(model, state)
        monitor.evolution = recorder

    def draw(it, t, st):
        """Redraw the monitoring figures; a plotting problem must never stop the run."""
        try:
            monitor.update(model.full_density(st), np.asarray(cache["J"]), it, t)
        except Exception as e:  # noqa: BLE001
            log(f"[exochem] plotting failed ({type(e).__name__}: {e}); continuing")

    def checkpoint(it, t, st, variation, history):
        if recorder is not None and (it == 0 or (it + 1) % cfg.evolution.every == 0):
            recorder.record(it + 1, t, model.full_density(st))
        if monitor is not None and (it + 1) % cfg.plots.every == 0:
            draw(it + 1, t, st)
        if (it + 1) % cfg.solver.nprint == 0:
            if write:
                output.write_state(model, st, out / "Concentration.dat")
                output.write_convergence(model, history, out)
                output.write_chemical_rate(model, model.full_density(st), np.asarray(cache["J"]), out / "ChemicalRate.dat")
                if recorder is not None:
                    recorder.write(out / "Evolution.dat")
            log(f"[exochem] iter {it + 1:7d}  t = {t:.4e} s  max|dn/dt|/n = {variation:.3e}")

    result = simulate.run(model, state, photolysis, nmax=nmax, callback=checkpoint)
    J = photolysis(result.state)
    log(f"[exochem] {result.status} after {result.iterations} iterations, t = {result.time:.4e} s "
        f"({time.time() - t0:.1f}s wall)")
    if recorder is not None:
        if recorder.it[-1] != result.iterations:
            recorder.record(result.iterations, result.time, model.full_density(result.state))
        if write:
            recorder.write(out / "Evolution.dat")
    if monitor is not None:
        draw(result.iterations, result.time, result.state)
    if write:
        output.write_all(model, result, jnp.asarray(J), out, wall_s=time.time() - t0)
        log(f"[exochem] results written to {out}")
    return model, result, J


def draw_saved(cfg: Config):
    """Draw the monitoring figures for the ``Concentration.dat`` of ``cfg`` (no run)."""
    from .io import tables
    from .plotting import monitor_from_config

    model = Model(cfg)
    cfg_imode = cfg.solver.imode
    cfg.solver.imode = 2
    state = model.initial_state()
    cfg.solver.imode = cfg_imode
    photo = model.photolysis()
    J = np.asarray(photo.rates(model.full_density(state)))
    mon = monitor_from_config(model, state if not cfg.plots.compare_to else None)
    mon.update(model.full_density(state), J, 0, 0.0)
    return mon.dir
