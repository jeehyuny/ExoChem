"""Readers for ExoChem input tables (species, reactions, thermodynamics, profiles)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------
# Species
# --------------------------------------------------------------------------
@dataclass
class SpeciesTable:
    """Rows of the species list file, in file order.

    ``kind`` is one of: ``X`` solved in full, ``F``
    photochemical equilibrium, ``C`` held constant.
    """
    name: list
    kind: list
    std: np.ndarray        # position in the list (1-based) = column of the density table
    mass: np.ndarray       # AMU
    mix: np.ndarray        # initial mixing ratio
    upper_flux: np.ndarray # extra upward flux at top  [cm-2 s-1]
    lower_type: np.ndarray # 1: fixed mixing ratio at bottom, 2: flux/deposition
    dep_vel: np.ndarray    # dry deposition velocity [cm s-1]
    lower_flux: np.ndarray # extra bottom flux [cm-2 s-1] (or fixed mixing, type 1)

    def select(self, *kinds):
        return [i for i, k in enumerate(self.kind) if k in kinds]


def load_species(path) -> SpeciesTable:
    """Read a species list.  A species' number is its position in the file (1, 2, 3 ...): its column in the
    density table."""
    rows = []
    with open(path) as f:
        next(f)
        for line in f:
            t = line.split()
            if len(t) >= 8:
                rows.append([t[0], t[1], str(len(rows) + 1)] + t[2:])
    unknown = [f"{r[0]} ({r[1]})" for r in rows if r[1] not in ("X", "F", "C")]
    if unknown:                                        # would otherwise be left out of the model silently
        raise ValueError(f"{path}: species kind must be X, F or C, not: {', '.join(unknown)}")
    return SpeciesTable(
        name=[r[0] for r in rows],
        kind=[r[1] for r in rows],
        std=np.array([int(r[2]) for r in rows]),
        mass=np.array([float(r[3]) for r in rows]),
        mix=np.array([float(r[4]) for r in rows]),
        upper_flux=np.array([float(r[5]) for r in rows]),
        lower_type=np.array([int(r[6]) for r in rows]),
        dep_vel=np.array([float(r[7]) for r in rows]),
        lower_flux=np.array([float(r[8]) for r in rows]),
    )


# --------------------------------------------------------------------------
# Misc
# --------------------------------------------------------------------------
def load_henry(path, nsp: int):
    """Henry's-law constants: (H298 [M/atm], dlnH/d(1/T) [K]) per species."""
    raw = np.array(Path(path).read_text().split(), dtype=float)[: 2 * nsp]
    v = np.zeros(2 * nsp)          # the shipped table covers fewer than nsp species
    v[: raw.size] = raw            # (the C code leaves the rest uninitialised)
    v = v.reshape(nsp, 2)
    return v[:, 0], v[:, 1]


def load_tp(path):
    """Return (height_km, log10_pressure_Pa, temperature_K) from a tp.dat file."""
    a = np.loadtxt(path)
    return a[:, 0], a[:, 1], a[:, 2]


# --------------------------------------------------------------------------
# Concentration.dat
# --------------------------------------------------------------------------
@dataclass
class ConcentrationFile:
    z: np.ndarray
    T: np.ndarray
    P: np.ndarray
    n: np.ndarray   # (nlayer, nsp) number densities [cm-3]


def read_concentration(path) -> ConcentrationFile:
    a = np.loadtxt(path, skiprows=2)
    return ConcentrationFile(z=a[:, 0], T=a[:, 3], P=a[:, 4], n=a[:, 5:])


def write_concentration(path, z_edges, zl, tl, pl, xx, names=None) -> None:
    """Density table; the header names each column (``names``, else the column number)."""
    nl, nsp = xx.shape
    heads = list(names) if names is not None else [str(i) for i in range(1, nsp + 1)]
    with open(path, "w") as f:
        f.write("z\t\tz0\t\tz1\t\tT\t\tP\t\t" + "".join(f"{h}\t\t" for h in heads) + "\n")
        f.write("km\t\tkm\t\tkm\t\tK\t\tPa\t\t\n")
        for j in range(nl):
            f.write(f"{zl[j]:f}\t{z_edges[j]:f}\t{z_edges[j + 1]:f}\t{tl[j]:f}\t{pl[j]:e}\t")
            f.write("".join(f"{v:e}\t" for v in xx[j]) + "\n")
