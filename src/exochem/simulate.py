"""Time integration to steady state (port of the main loop of the C driver).

Each iteration takes one linearised backward-Euler step::

    (I - dt J) (dn/dt) = f(n),        n <- max(n + dt * dn/dt, 0)

The step size is halved until the largest relative change ``max |dn/dt| dt /
max(n, floor)`` is below 0.3, then adapted for the next iteration.  The run is
converged when ``max |dn/dt| / max(n, floor)`` (ignoring the top 8 layers, where
escape makes convergence slow) drops below ``solver.tol``.  ``floor`` is ``solver.minnum``, or
``solver.minmix`` times the layer's number density if that is larger.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import jax.numpy as jnp
import numpy as np

from .model import Model, State
from .physics.atmosphere import max_kzz
from .solver import implicit_step

# (emax upper bound, next-step growth factor), checked in this order (C logic)
_GROWTH = [(0.001, 10.0), (0.003, 5.0), (0.01, 2.0), (0.03, 1.5), (0.05, 1.3), (0.10, 1.1)]



def density_floor(solver, total_density) -> np.ndarray:
    """Smallest density [cm-3] used in the relative change, per layer, as a column vector."""
    return np.maximum(solver.minnum, solver.minmix * np.asarray(total_density))[:, None]


def next_step_factor(emax: float) -> float:
    """Step-size factor for the next iteration, as in the C code."""
    fac = 1.0
    if emax > 0.15:
        fac = 0.9
    if emax > 0.20:
        fac = 0.7
    for bound, g in _GROWTH[::-1]:         # smallest bound last overrides, like the C if-chain
        if emax < bound:
            fac = g
    return fac


@dataclass
class History:
    t: list = field(default_factory=list)
    dt: list = field(default_factory=list)
    variation: list = field(default_factory=list)   # convergence metric (top 8 layers excluded)
    control: list = field(default_factory=list)     # step-control metric (all layers)
    worst_layer: list = field(default_factory=list) # layer index of the step-control maximum
    worst_species: list = field(default_factory=list)  # solved-species index of that maximum
    last_rel: object = None                         # (nlayer, nx) |dn/dt|/n of the latest step


@dataclass
class Result:
    state: State
    time: float
    iterations: int
    converged: bool
    status: str
    history: History


def run(
    model: Model,
    state: State,
    photolysis: Optional[Callable[[State], jnp.ndarray]] = None,
    nmax: Optional[int] = None,
    callback: Optional[Callable[[int, float, State, float, History], None]] = None,
    verbose: bool = False,
) -> Result:
    cfg = model.cfg.solver
    nmax = cfg.nmax if nmax is None else nmax
    nl, nx = state.y.shape
    tslimit = model.atm.thickl**2 / max_kzz(model.cfg, model.atm) / 4.0 * cfg.tspeed
    tstep = min(cfg.tstep_init, tslimit)

    include = np.ones((nl, nx), bool)
    include[0, model.fixed] = False                 # frozen lower-boundary species
    include_conv = include.copy()
    include_conv[-8:] = False                       # ignore the top 8 layers for convergence

    y, c, f = (jnp.asarray(a) for a in (state.y, state.c, state.f))
    t, hist, status, converged = 0.0, History(), "max iterations reached", False
    have_f = f.shape[1] > 0
    floor = density_floor(cfg, model.atm.MM)
    it = -1
    for it in range(nmax):
        st = State(y, c, f)
        if it > 0 and model.cfg.transport.dynamic_composition:
            model.update_transport(st)      # mmw, diffusion and escape follow the evolving composition
        J = photolysis(st) if photolysis is not None else model.J
        fvec, D, L, U = model.rhs_and_jacobian(st, J)
        f_next = model.kinetics.fast_equilibrium(y, c, f, J) if have_f else f

        emax, tstep = 1.0, 2.0 * tstep
        while emax > 0.3:
            tstep *= 0.5
            dydt = implicit_step(D, L, U, fvec, tstep)
            rel = np.abs(np.asarray(dydt)) / np.maximum(floor, np.asarray(y))
            if not np.isfinite(rel).all():
                return Result(State(y, c, f), t, it, False, "singular matrix", hist)
            control = rel[include].max()
            emax = control * tstep
            if tstep < 1e-300:
                return Result(State(y, c, f), t, it, False, "time step underflow", hist)
        variation = rel[include_conv].max()
        worst = np.unravel_index(np.argmax(np.where(include, rel, 0.0)), rel.shape)
        hist.t.append(t); hist.dt.append(tstep); hist.variation.append(variation)
        hist.control.append(control); hist.worst_layer.append(int(worst[0])); hist.worst_species.append(int(worst[1]))
        hist.last_rel = np.where(include, rel, 0.0)

        if it > 10 and variation < cfg.tol:
            converged, status = True, "converged"
            break
        if t > cfg.tmax_total:
            status = "reached maximum integration time"
            break

        y = jnp.maximum(y + tstep * dydt, 0.0)
        f = f_next
        t += tstep
        tstep_old = tstep
        tstep = float(np.clip(tstep_old * next_step_factor(emax), cfg.tstep_min, cfg.tstep_max))
        tstep = min(tstep, tslimit)
        if verbose:
            print(f"iter {it + 1}  t={t:.4e} s  dt={tstep_old:.3e}  variation={variation:.3e}")
        if callback is not None:
            callback(it, t, State(y, c, f), variation, hist)
    return Result(State(y, c, f), t, it + 1, converged, status, hist)
