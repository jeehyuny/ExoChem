"""Gas-phase chemical equilibrium (initial condition for ``imode: 0``).

Gibbs-energy minimisation by the method of White, Johnson & Dantzig (1958), using the NASA thermodynamics of
the species in the model and the element counts of their molecular graphs.
"""
from __future__ import annotations

import numpy as np

from .chemistry.mechanism import P_STANDARD
from .constants import R_GAS
from .model import Model, State

CAL_TO_JOULE = 4.184
ATM_TO_PA = 1.01325e5
NATOMS = 23
TINY = 1.0e-90
ELEMENT_FLOOR = 1.0e-60       # an element absent from atom.dat still gets this abundance, so the Gibbs solve stays well posed


def read_atoms(path) -> np.ndarray:
    """Elemental abundances (relative to H=1 scale of the file), floored at ``ELEMENT_FLOOR``."""
    rows = [l.split() for l in open(path) if l.strip()]
    b = np.array([float(r[2]) for r in rows[:NATOMS]])
    return np.maximum(b, ELEMENT_FLOOR)


def _start(a_ij, b_j):
    """Positive, mass-balanced starting abundances (``chem_start``)."""
    total = a_ij.sum(axis=0)
    small = np.min(b_j / total)
    y = np.full(a_ij.shape[0], small)
    b_test = a_ij.T @ y
    single = a_ij.sum(axis=1) == 1                         # bare atoms absorb the remainder
    for j in range(a_ij.shape[1]):
        atoms = np.where(single & (a_ij[:, j] == 1))[0]
        if atoms.size:                                     # one bare atom takes the remainder (the first listed, e.g. O not O(1D))
            y[atoms[0]] += b_j[j] - b_test[j]
    if (y < -1e-10).any():
        raise RuntimeError("negative initial abundance in equilibrium start")
    return np.abs(y)


def solve_layer(P_pa, g0, a_ij, b_j, y, max_count=20000):
    """One P-T point; returns ``y``, or ``None`` if the iteration stalled before converging."""
    P = P_pa / ATM_TO_PA
    nm, na = a_ij.shape
    count = 0
    a_f = a_ij.astype(float)
    while True:
        y_sum = y.sum()
        f_y = y * (g0 + np.log(P) + np.log(y / y_sum))
        M = np.zeros((na + 1, na + 1))
        M[:na, :na] = (a_f.T * y) @ a_f
        b_test = a_f.T @ y
        M[na, :na] = b_test
        M[:na, na] = b_test
        rhs = np.append(a_f.T @ f_y, f_y.sum())
        sol = np.linalg.solve(M, rhs)
        pi, u = sol[:na], sol[na]
        x = -f_y + (y / y_sum) * (u + 1) * y_sum + (a_f @ pi) * y
        delta = x - y
        pos = y > TINY
        delta_max = abs(delta[0] / y[0]) if y[0] != TINY else 0.0
        if pos[1:].any():
            delta_max = max(delta_max, np.max(np.abs(delta[1:][pos[1:]] / y[1:][pos[1:]])))
        lam = -1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = y / delta
        cand = (ratio > lam) & (delta < 0.0) & pos
        if cand.any():
            lam = ratio[cand].max()
        if lam != -1.0 and lam < -0.0001:
            lam += 0.0001
        if count == 0 and lam < -0.0001:
            lam = -0.0001
        y = np.maximum(y - lam * delta, TINY)
        count += 1
        if not (count < max_count and (delta_max >= 0.001 or lam + 1.0 > 0.000001)):
            break
    if count == max_count:
        print("WARNING: equilibrium did not converge (lambda=%g)" % lam)
        return None
    bt = a_f.T @ y
    if (np.abs((bt - b_j) / b_j) > 0.1)[b_j > 1e-20].any():
        raise RuntimeError("equilibrium: element mass balance not conserved")
    return y


def equilibrium_mixing_ratios_assembled(asm, atom_file, P_pa, T):
    """Equilibrium mixing ratios of the species of an assembly, from their NASA thermodynamics.

    The species are those with thermo data; their element composition comes from the molecular graphs and the
    elemental abundances from ``atom.dat`` (matched by element symbol).  Returns ``(numbers, mixing ratios)``
    with shape ``(nlayer, nspecies)``, like :func:`equilibrium_mixing_ratios`.
    """
    nums = [n for n in sorted(asm.graphs) if n in asm.thermo]
    counts = []
    for n in nums:
        c: dict = {}
        for a in asm.graphs[n].atoms:
            c[a.element] = c.get(a.element, 0) + 1
        counts.append(c)
    elements = sorted({e for c in counts for e in c})
    rows = [l.split() for l in open(atom_file) if l.strip()][:NATOMS]
    abundance = {r[1]: float(r[2]) for r in rows}
    b_j = np.maximum(np.array([abundance.get(e, 0.0) for e in elements]), ELEMENT_FLOOR)
    a_ij = np.array([[c.get(e, 0) for e in elements] for c in counts])
    y0 = _start(a_ij, b_j)
    out = np.zeros((len(T), len(nums)))
    failed = []
    for l, (p, t) in enumerate(zip(P_pa, T)):
        # NASA.g_rt is referred to P_STANDARD (1 bar); solve_layer works with P in atm, so refer it to 1 atm
        g0 = np.array([float(asm.thermo[n].g_rt(t)) for n in nums]) - np.log(P_STANDARD / ATM_TO_PA)
        y = solve_layer(p, g0, a_ij, b_j, y0.copy())
        if y is None:
            out[l] = np.nan
            failed.append(l)
            continue
        out[l] = y / y.sum()
    if failed:
        print("equilibrium: layers %s did not converge; their start values are interpolated from the neighbouring layers" % failed)
    return np.array(nums), out


def _fill_nans(mix: np.ndarray) -> np.ndarray:
    """Log-linear interpolation across NaN layers (``checkmixequil``)."""
    mix = mix.copy()
    nl = mix.shape[0]
    for s in range(mix.shape[1]):
        col = mix[:, s]
        bad = np.isnan(col)
        if not bad.any():
            continue
        good = np.where(~bad)[0]
        if good.size == 0 or good[0] > 0:
            col[: (good[0] if good.size else nl)] = 1e-30
        for k in np.where(np.isnan(col))[0]:
            lo = good[good < k]
            hi = good[good > k]
            if lo.size and hi.size:
                k1, k2 = lo[-1], hi[0]
                col[k] = np.exp(np.log(col[k1]) + (np.log(col[k2]) - np.log(col[k1])) * (k - k1) / (k2 - k1))
            else:
                col[k] = 1e-30
    return mix


def equilibrium_state(model: Model) -> State:
    cfg, atm, sp = model.cfg, model.atm, model.species
    asm = model.assembly                                  # thermochemistry from the mechanism's own NASA data
    std, ymol = equilibrium_mixing_ratios_assembled(asm, cfg.out_dir / "atom.dat", atm.pl, atm.tl)
    col_of = {int(s): i for i, s in enumerate(std) if s != 0}

    def mix_for(stds):
        m = np.zeros((atm.nlayer, len(stds)))
        for j, s in enumerate(stds):
            if int(s) in col_of:
                m[:, j] = ymol[:, col_of[int(s)]]
        return m

    floor = 1e-60                                          # species without thermo data: negligible, not exactly zero
    mix_x = np.maximum(_fill_nans(mix_for(model.std_x)), floor)
    mix_f = np.maximum(_fill_nans(mix_for(sp.std[model.if_])), floor)
    MM = atm.MM[:, None]
    y = MM * mix_x
    f = MM * mix_f
    c = MM * sp.mix[model.ic][None, :]
    return State(y=y, c=c, f=f)
