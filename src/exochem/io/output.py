"""Writers for the run output files."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..chemistry.network import reaction_label
from . import tables


def write_state(model, state, path) -> None:
    """``Concentration.dat`` (restartable with ``imode: 2``)."""
    xx = model.full_density(state)
    tables.write_concentration(path, model.atm.z, model.atm.zl, model.atm.tl, model.atm.pl, xx, names=model.column_names())


def write_photorates(model, J, path) -> None:
    """``Photorate.dat``: the photolysis rate coefficient [s-1] of every photolysis reaction at the top layer, labelled
    as in ``ChemicalRate.dat`` (``photolysis-N``, with N the reaction's position in ``photolysis_reactions.dat``)."""
    with open(path, "w") as f:
        f.write("Reaction\tPhotolysis rate coefficient at the top layer [s-1]\n")
        for std, col in zip(model.network.p_std, J.T):
            f.write(f"{reaction_label('P', std)}\t{col[-1]:e}\n")


def write_convergence(model, history, out_dir) -> None:
    """Convergence.dat: one line per step, naming the species that limits the time step.

    ConvergenceSpecies.dat: every solved species ranked by its current worst
    |dn/dt|/n and the altitude where that occurs, to help decide which species
    to make constant ('C') or fast ('F') in the species list.
    """
    out = Path(out_dir)
    sp, zl = model.species, model.atm.zl
    names = [sp.name[i] for i in model.ix]
    with open(out / "Convergence.dat", "w") as f:
        f.write("# time[s]  convergence(top 8 layers excluded)  step-control  z[km]  species  dt[s]\n")
        for t, v, c, l, s, dt in zip(history.t, history.variation, history.control,
                                     history.worst_layer, history.worst_species, history.dt):
            f.write(f"{t:e} {v:e} {c:e} {zl[l]:f} {names[s]} {dt:e}\n")
    rel = history.last_rel
    if rel is None:
        return
    rows = sorted(((rel[:, s].max(), s) for s in range(rel.shape[1])), reverse=True)
    with open(out / "ConvergenceSpecies.dat", "w") as f:
        f.write("# species ranked by max over layers of |dn/dt|/n at the latest step\n")
        f.write("# rank  species  kind  max|dn/dt|/n  z[km]  layer\n")
        for rank, (v, s) in enumerate(rows, 1):
            l = int(rel[:, s].argmax())
            f.write(f"{rank:4d}  {names[s]:12s} {sp.kind[model.ix[s]]}  {v:.4e}  {zl[l]:10.4f}  {l}\n")


def write_status(result, path, wall_s=None) -> None:
    """Append the outcome of the run to Convergence.dat, as comment lines so the table stays readable."""
    variation = result.history.variation[-1] if result.history.variation else float("nan")
    with open(path, "a") as f:
        f.write(f"# {result.status}\n")
        f.write(f"# Variation is {variation:e} and Duration is {result.time:e}\n")
        if wall_s is not None:
            h, rest = divmod(int(round(wall_s)), 3600)
            f.write(f"# Wall time is {h:d}:{rest // 60:02d}:{rest % 60:02d} (h:mm:ss), {wall_s:.1f} s\n")


def write_all(model, result, J, out_dir, wall_s=None) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_state(model, result.state, out / "Concentration.dat")
    write_photorates(model, J, out / "Photorate.dat")
    write_convergence(model, result.history, out)
    write_chemical_rate(model, model.full_density(result.state), np.asarray(J), out / "ChemicalRate.dat")
    write_status(result, out / "Convergence.dat", wall_s)          # after write_convergence, which rewrites the file
    (out / "ChemStatus.dat").unlink(missing_ok=True)                 # written by earlier versions; now out of date


def net_reaction_rates(model, xx, J):
    """Net rate (forward - reverse) of every reaction in every layer [cm-3 s-1].

    Returns ``(labels, rate)`` with ``rate`` of shape (n_reactions, nlayer): first the thermal reactions
    (RMG YAML, then manual YAML, each in file order), then the photolysis reactions.
    """
    net = model.network
    x = np.concatenate([xx, np.ones((xx.shape[0], 1))], axis=1)                # padding column = 1
    rf = net.kf * x[:, net.react[:, 0]] * x[:, net.react[:, 1]] * x[:, net.react[:, 2]]
    rr = net.kr * x[:, net.prod[:, 0]] * x[:, net.prod[:, 1]] * x[:, net.prod[:, 2]]
    thermal = (rf - rr).T                                                      # (n, nlayer)
    labels = [reaction_label(k, n) for k, n in zip(net.kind, net.std)]
    rows = list(thermal)
    J = np.asarray(J)
    for i in range(net.n_photo):
        labels.append(reaction_label("P", net.p_std[i]))
        rows.append(J[:, i] * xx[:, net.p_react[i]])
    return labels, np.array(rows)


def write_chemical_rate(model, xx, J, path) -> None:
    """``ChemicalRate.dat``: one row per reaction (its label, e.g. ``rmg-490``, then one net rate per layer,
    bottom to top)."""
    labels, rate = net_reaction_rates(model, xx, J)
    with open(path, "w") as f:
        f.write("Reaction\tRate [cm-3 s-1] per layer, bottom to top\n")
        for lab, row in zip(labels, rate):
            f.write(lab + "\t" + "\t".join(f"{v:e}" for v in row) + "\t\n")
