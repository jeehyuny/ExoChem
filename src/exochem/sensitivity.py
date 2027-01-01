"""Sensitivity analysis: which reactions control the abundance of one species at one pressure level?

The normalized sensitivity coefficient of reaction ``i`` is (Yang et al. 2025, ApJL, sect. 2.4)

    S_i = d ln X / d ln k_i ,

with X the mixing ratio of the target species at the chosen pressure and k_i the rate coefficient of
reaction i (forward and reverse together for thermal reactions, so the equilibrium constant is kept).

Step 1 - adjoint screening (seconds, all reactions).  At steady state the right-hand side vanishes,
``F(y; k) = 0``, so ``dy/d ln k_i = -A^{-1} dF/d ln k_i`` with ``A = dF/dy`` the model Jacobian.  With the
adjoint vector ``A^T lam = g`` (``g`` selects ln X at the target pressure) every reaction needs only a dot
product, ``S_i = -lam . dF/d ln k_i``, so one linear solve ranks all reactions.  This is a *local*
derivative.  It holds the photolysis rates (hence UV shielding) and the composition-dependent transport
terms fixed, exactly like the Jacobian used by the time stepper.

Step 2 - verification (optional, slow).  The ``candidates`` most sensitive reactions are re-run to steady
state, starting from the baseline, with their rate coefficient multiplied by ``factor`` (0.1 in the paper); then
``S_i = ln(X_perturbed / X_base) / ln(factor)`` and the final ranking uses this value.  It includes every
feedback and the non-linearity.
"""
from __future__ import annotations

import copy
import json
import multiprocessing as mp
import time
from concurrent.futures import FIRST_COMPLETED, BrokenExecutor, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .chemistry.network import reaction_label
from .config import Config
from .model import Model, State


@dataclass
class Reaction:
    label: str            # "G209", "P52", ...
    equation: str
    s_adjoint: float
    s_perturbed: float = float("nan")


# ---------------------------------------------------------------------------
def locate(pl: np.ndarray, p0: float):
    """Layers ``a`` (higher pressure) and ``b`` bracketing ``p0`` and the weight ``w`` of ``a`` so that
    ``ln X(p0) = w ln X_a + (1 - w) ln X_b`` (linear in ln P)."""
    lnp = np.log(pl)
    if not (lnp[-1] < np.log(p0) < lnp[0]):
        raise ValueError(f"sensitivity.pressure_pa = {p0:g} Pa is outside the model range "
                         f"{pl[-1]:.3g}-{pl[0]:.3g} Pa")
    b = int(np.searchsorted(-lnp, -np.log(p0)))
    a = b - 1
    return a, b, (np.log(p0) - lnp[b]) / (lnp[a] - lnp[b])


def species_names(species) -> list[str]:
    """The species asked for, as a list: a name, "O2,SO", or a list of names ([O2, SO] in YAML)."""
    items = species.split(",") if isinstance(species, str) else species
    if not isinstance(items, (list, tuple)):
        items = [items]
    # YAML reads a bare NO (nitric oxide) as the boolean false
    names = ["NO" if s is False else str(s).strip() for s in items]
    return [n for n in names if n]


def resolve_species(model: Model, species) -> int:
    """Density-table column number (1-based) of a species given by name."""
    sp_ = model.species
    s = str(species).strip()
    for n, std in zip(sp_.name, sp_.std):
        if n == s:
            return int(std)
    raise ValueError(f"sensitivity.species: unknown species '{species}'")


def mixing_ratio_at(model: Model, xx: np.ndarray, std: int, p0: float) -> float:
    a, b, w = locate(model.atm.pl, p0)
    x = xx[:, std - 1] / model.atm.MM
    return float(np.exp(w * np.log(x[a]) + (1 - w) * np.log(x[b])))


def _name(model: Model, std: int) -> str:
    for n, s in zip(model.species.name, model.species.std):
        if int(s) == std:
            return n
    return str(std)


def _equation(model: Model, react, prod) -> str:
    nsp = model.nsp
    side = lambda cols: " + ".join(_name(model, int(c) + 1) for c in cols if c != nsp)  # noqa: E731
    return f"{side(react)} -> {side(prod)}"


# ---------------------------------------------------------------------------
def adjoint_sensitivities(model: Model, state: State, J: np.ndarray, std: int, p0: float) -> list[Reaction]:
    """Normalized sensitivity of the mixing ratio of species ``std`` at ``p0`` [Pa] to every reaction."""
    nl, nx = model.atm.nlayer, model.nx
    hit = np.where(model.std_x == std)[0]
    if hit.size == 0:
        raise ValueError(f"{_name(model, std)} is not a solved (X) species; its abundance is not "
                         "determined by the steady-state equations")
    if len(model.if_):
        import warnings
        warnings.warn("fast (F) species are held at equilibrium; their response is not in the adjoint result")
    j = int(hit[0])

    _, D, L, U = model.rhs_and_jacobian(state, np.asarray(J))
    D, L, U = np.asarray(D), np.asarray(L), np.asarray(U)
    data, idx, ptr = [], [], [0]
    for l in range(nl):
        if l > 0:
            data.append(L[l]); idx.append(l - 1)
        data.append(D[l]); idx.append(l)
        if l < nl - 1:
            data.append(U[l]); idx.append(l + 1)
        ptr.append(len(idx))
    M = sp.bsr_matrix((np.array(data), idx, ptr), shape=(nl * nx, nl * nx)).tocsc()

    free = np.ones(nl * nx, bool)
    free[np.asarray(model._fix_idx, int)] = False             # frozen lower-boundary species have no equation
    A = M[free][:, free].tocsc()

    y = np.asarray(state.y)
    a, b, w = locate(model.atm.pl, p0)
    if y[a, j] <= 0 or y[b, j] <= 0:
        raise ValueError("the target species has zero abundance at the chosen pressure")
    g = np.zeros(nl * nx)
    g[a * nx + j], g[b * nx + j] = w / y[a, j], (1 - w) / y[b, j]
    lam = np.zeros(nl * nx)
    lam[free] = spla.splu(A, permc_spec="NATURAL").solve(g[free], trans="T")

    lam_full = np.zeros((nl, model.nsp + 1))                  # (layer, species column); padding column = 0
    lam_full[:, model.layout.xcols] = lam.reshape(nl, nx)

    net = model.network
    xx = np.asarray(model.full_density(state))
    x = np.concatenate([xx, np.ones((nl, 1))], axis=1)
    net_rate = (net.kf * x[:, net.react[:, 0]] * x[:, net.react[:, 1]] * x[:, net.react[:, 2]]
                - net.kr * x[:, net.prod[:, 0]] * x[:, net.prod[:, 1]] * x[:, net.prod[:, 2]])
    d_lam = lam_full[:, net.prod].sum(axis=2) - lam_full[:, net.react].sum(axis=2)
    s_th = -(net_rate * d_lam).sum(axis=0)

    out = [Reaction(reaction_label(k, n), _equation(model, net.react[i], net.prod[i]), float(s))
           for i, (k, n, s) in enumerate(zip(net.kind, net.std, s_th))]
    if net.n_photo:
        rate_p = np.asarray(J) * x[:, net.p_react]
        d_lam_p = lam_full[:, net.p_prod].sum(axis=2) - lam_full[:, net.p_react]
        s_ph = -(rate_p * d_lam_p).sum(axis=0)
        out += [Reaction(reaction_label("P", n), _equation(model, [net.p_react[i]], net.p_prod[i]), float(s))
                for i, (n, s) in enumerate(zip(net.p_std, s_ph))]
    return out


# ---------------------------------------------------------------------------
def _perturbed_run(args):
    """One verification run (top level so that it can be sent to another process)."""
    cfg, label, factor, std, p0, x_base = args
    from .driver import run_config
    model, res, _ = run_config(cfg, write=False, verbose=False, rate_scale={label: factor})
    x = mixing_ratio_at(model, np.asarray(model.full_density(res.state)), std, p0)
    return label, float(np.log(x / x_base) / np.log(factor)), res.converged


def _rerun_all(jobs_args, jobs: int, path: Path, log=print, max_hours: float = 0.0, about=None) -> list[tuple]:
    """Run the perturbed cases, saving each one to ``path`` as soon as it finishes.

    A later call reuses the saved results of the same case (reaction, species, pressure, factor, baseline value and
    solver limits), so an interrupted analysis continues where it stopped.  Delete the file to run everything again.

    While cases are unfinished they are listed in ``pending.txt`` next to ``path`` (``about`` maps a reaction label to
    the text shown there), so it is known which ones were slow even if the program is killed.  With ``max_hours > 0``
    the cases run in worker processes, which are stopped after that time, or earlier if the last one or two take more
    than half as long again as all the others did.
    """
    def key(args):
        cfg, label, factor, std, p0, x_base = args
        s = cfg.solver
        return json.dumps([label, int(std), f"{p0:g}", f"{factor:g}", f"{x_base:.6e}",
                           s.tol, s.minnum, s.minmix, s.nmax])

    saved = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
                saved[r["key"]] = tuple(r["result"])
            except (ValueError, KeyError):          # a line cut off when the program was stopped
                continue
    results = [saved[key(a)] for a in jobs_args if key(a) in saved]
    todo = [a for a in jobs_args if key(a) not in saved]
    total = len(jobs_args)
    if results:
        log(f"[sensitivity] {len(results)}/{total} re-runs read from {path.name}")

    pending_file = path.with_name("pending.txt")
    pending = [a[1] for a in todo]

    def note_pending(reason="running or waiting"):
        if not pending:
            pending_file.unlink(missing_ok=True)
            return
        head = (f"# {len(pending)} of {total} re-runs not finished ({reason}); "
                f"last updated {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        pending_file.write_text(head + "".join(f"{label:<14} {(about or {}).get(label, '')}\n" for label in pending))

    note_pending()
    with open(path, "a") as f:
        f.write("\n")                               # keeps a new entry apart from a cut-off line

        def keep(args, result):
            f.write(json.dumps({"key": key(args), "result": list(result)}) + "\n")
            f.flush()
            results.append(result)
            label, _, converged = result
            pending.remove(label)
            note_pending()
            log(f"[sensitivity] {len(results)}/{total} done: {label}" + ("" if converged else "  (not converged)"))

        if todo and (jobs > 1 or max_hours > 0):
            _run_in_workers(todo, jobs, max_hours, keep, note_pending, pending, log)
        else:
            for a in todo:
                keep(a, _perturbed_run(a))
    return results


def _run_in_workers(todo, jobs, max_hours, keep, note_pending, pending, log) -> None:
    """Run ``todo`` in ``jobs`` processes, stopping what is left when it takes too long."""
    ex = ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn"))
    start, rest, finished = time.monotonic(), None, 0
    futures = {ex.submit(_perturbed_run, a): a for a in todo}
    left = set(futures)
    stop = None
    try:
        while left:
            timeout, why = None, None
            if max_hours > 0:
                now = time.monotonic() - start
                end, why = 3600.0 * max_hours, f"time limit of {max_hours:g} h"
                # stragglers: only after enough others have finished to say how long a case takes
                if len(left) <= 2 and finished >= 5 * len(left):
                    rest = now if rest is None else rest
                    if 1.5 * rest < end:
                        end, why = 1.5 * rest, "much slower than all the others"
                timeout = max(end - now, 0.0)
            done, left = wait(left, timeout=timeout, return_when=FIRST_COMPLETED)
            if not done:
                stop = why
                break
            for future in done:
                error = future.exception()
                if isinstance(error, BrokenExecutor):
                    raise error
                if error is not None:
                    log(f"[sensitivity] WARNING: the run perturbing {futures[future][1]} failed: {error}")
                    continue
                keep(futures[future], future.result())
                finished += 1
    finally:
        workers = list((ex._processes or {}).values())
        ex.shutdown(wait=not left, cancel_futures=True)
        if left:                                      # stopped, failed or interrupted: do not leave workers behind
            for worker in workers:
                worker.terminate()
        if pending:
            note_pending(f"stopped: {stop}" if stop else "failed or interrupted")
    if stop:
        log(f"[sensitivity] WARNING: stopped ({stop}) with no result for: {', '.join(pending)}")


def has_converged_result(cfg: Config) -> bool:
    """True if the output directory holds a converged result that can be restarted from.

    The outcome is at the end of ``Convergence.dat``; folders from earlier versions have it in ``ChemStatus.dat``.
    """
    restart = cfg.path(cfg.paths.restart_file) if cfg.paths.restart_file else cfg.concentration_file
    log, old = cfg.out_dir / "Convergence.dat", cfg.out_dir / "ChemStatus.dat"
    if not restart.exists():
        return False
    if log.exists():
        with open(log, "rb") as f:                                   # only the end of the file is needed
            f.seek(max(0, log.stat().st_size - 500))
            tail = f.read().decode(errors="replace").splitlines()
        if "# converged" in tail:
            return True
    # an old status file counts only if no later run has rewritten the log
    if old.exists() and (not log.exists() or old.stat().st_mtime >= log.stat().st_mtime):
        return old.read_text().split()[:1] == ["converged"]
    return False


def run_sensitivity(cfg: Config, *, species=None, pressure_pa=None, top=None,
                    jobs=None, candidates=None, log=print) -> list[Reaction]:
    """Baseline run -> adjoint shortlist -> re-runs of the shortlisted reactions.  Returns all reactions, most sensitive first.

    With several species, the baseline run is shared and each species is analysed in turn; its files carry the
    species name (``Sensitivity_O2.dat``), and the result is a dict ``{species: reactions}``.
    """
    from .driver import run_config
    from .io import output

    sc = cfg.sensitivity
    names = species_names(sc.species if species is None else species)
    if not names:
        raise ValueError("sensitivity.species is empty")
    p0 = sc.pressure_pa if pressure_pa is None else float(pressure_pa)
    top = sc.top if top is None else int(top)
    jobs = sc.jobs if jobs is None else int(jobs)
    candidates = max(top, sc.candidates if candidates is None else int(candidates))

    out = cfg.out_dir / "sensitivity"
    out.mkdir(parents=True, exist_ok=True)

    log("[sensitivity] baseline run to steady state")
    model, res, J = run_config(cfg, write=False, verbose=False)
    if not res.converged:
        log(f"[sensitivity] WARNING: the baseline run did not converge ({res.status}); the steady-state "
            "sensitivities are not reliable")
    stds = [resolve_species(model, n) for n in names]          # all names are checked before any re-run
    results_by_species = {}
    for name, std in zip(names, stds):
        tag = f"_{_name(model, std)}" if len(names) > 1 else ""
        xx = np.asarray(model.full_density(res.state))
        x_base = mixing_ratio_at(model, xx, std, p0)
        log(f"[sensitivity] {_name(model, std)} mixing ratio at {p0:g} Pa: {x_base:.4e}")

        rxns = adjoint_sensitivities(model, res.state, np.asarray(J), std, p0)
        rxns = sorted((r for r in rxns if np.isfinite(r.s_adjoint) and r.s_adjoint != 0.0),
                      key=lambda r: -abs(r.s_adjoint))

        if top > 0:
            base_file = out / "Concentration.dat"
            output.write_state(model, res.state, base_file)
            c2 = copy.deepcopy(cfg)
            c2.solver.imode = 2
            c2.paths.restart_file = str(base_file)
            c2.plots.every = 0
            c2.evolution.every = 0
            jobs_args = [(c2, r.label, sc.factor, std, p0, x_base) for r in rxns[:candidates]]
            log(f"[sensitivity] re-running the {len(jobs_args)} most sensitive reactions (adjoint) with k x {sc.factor:g} "
                f"({jobs} job{'s' if jobs > 1 else ''})")
            byl = {r.label: r for r in rxns}
            about = {r.label: f"S(adjoint) {r.s_adjoint:9.3f}  {r.equation}" for r in rxns[:candidates]}
            results = _rerun_all(jobs_args, jobs, out / "reruns.jsonl", log, sc.max_hours, about)
            unfinished = [r for r in rxns[:candidates] if r.label not in {label for label, _, _ in results}]
            for label, s, converged in results:
                byl[label].s_perturbed = s if converged else float("nan")
                if not converged:
                    log(f"[sensitivity] WARNING: the run perturbing {label} did not converge")
            # rank by the verified value; reactions that were not re-run (or did not converge) follow
            done = sorted((r for r in rxns if np.isfinite(r.s_perturbed)), key=lambda r: -abs(r.s_perturbed))
            rxns = done + [r for r in rxns if not np.isfinite(r.s_perturbed)]

        _write_table(out / f"Sensitivity{tag}.dat", rxns, _name(model, std), p0, x_base, sc.factor)
        _plot(out / f"sensitivity{tag}.png", rxns[:top], _name(model, std), p0, sc.factor, cfg.plots.dpi)
        log(f"\nTop {min(top, len(rxns))} reactions for {_name(model, std)} at {p0:g} Pa "
            f"(ranked by the re-run S):")
        log(_format(rxns[:top]))
        log(f"[sensitivity] results written to {out}")
        if top > 0 and unfinished:
            log(f"[sensitivity] WARNING: {len(unfinished)} shortlisted reaction(s) have no re-run result, so the "
                f"ranking may be incomplete (run the same command again to finish them):")
            log("\n".join(f"      {r.label:<8} S(adjoint) {r.s_adjoint:9.4f}  {r.equation}" for r in unfinished))
        results_by_species[name] = rxns
    return results_by_species[names[0]] if len(names) == 1 else results_by_species


# ---------------------------------------------------------------------------
def _format(rxns) -> str:
    head = f"{'rank':>4}  {'reaction':<8} {'S (adjoint)':>11} " + f"{'S (k x factor)':>14} " + " equation"
    rows = [head]
    for i, r in enumerate(rxns, 1):
        pert = f"{r.s_perturbed:14.4f} "
        rows.append(f"{i:4d}  {r.label:<8} {r.s_adjoint:11.4f} {pert} {r.equation}")
    return "\n".join(rows)


def _write_table(path: Path, rxns, name, p0, x_base, factor) -> None:
    with open(path, "w") as f:
        f.write(f"# normalized sensitivity S = d ln X / d ln k of the {name} mixing ratio at {p0:g} Pa "
                f"(baseline {x_base:.6e}); reactions with S = 0 omitted\n")
        f.write("# S_adjoint: local derivative from one adjoint solve" +
                (f"; S_perturbed: ln(X_pert/X_base)/ln({factor:g}) from a steady-state re-run (nan = not re-run); "
                 "ranked by S_perturbed where available" if factor else "") + "\n")
        f.write("# rank  reaction  S_adjoint  S_perturbed  equation\n")
        for i, r in enumerate(rxns, 1):
            f.write(f"{i:5d}  {r.label:<8} {r.s_adjoint:12.5e} {r.s_perturbed:12.5e}  {r.equation}\n")


def _plot(path: Path, rxns, name, p0, factor, dpi: int = 600) -> None:
    """Bars: S from the re-runs with k x ``factor`` (only the reactions that were re-run).  If no re-run
    converged: the local adjoint S, a first guess, and labelled as one."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not rxns:
        return
    verified = factor is not None and any(np.isfinite(r.s_perturbed) for r in rxns)
    if verified:                      # the adjoint only picks the candidates; it stays in Sensitivity.dat
        rxns = [r for r in rxns if np.isfinite(r.s_perturbed)]
    n = len(rxns)
    fig, ax = plt.subplots(figsize=(10, 0.45 * n + 1.8))
    y = np.arange(n)[::-1]
    bars = np.array([r.s_perturbed if verified else r.s_adjoint for r in rxns])
    ax.barh(y, bars, color=np.where(bars >= 0, "tab:blue", "tab:red"), height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.label}  {r.equation}" for r in rxns], fontsize=10)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel(f"S = d ln [{name}] / d ln k   (at {p0:g} Pa = {p0 / 100:g} mbar)"
                  + (f"\nfrom re-runs with k x {factor:g}" if verified else "\nadjoint first guess, not re-run"), fontsize=12)
    ax.set_title("Most sensitive reactions (positive: promotes, negative: suppresses)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
