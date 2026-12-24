"""Loader for the photolysis inputs (three files, all keyed by species name):

* ``photolysis_species.txt``   adjacency lists (blank-line separated blocks, first line = name)
* ``photolysis_reactions.dat`` ``reactant => product [+ product [+ product]]   wl_min wl_max`` per channel
* ``photolysis_thermo.dat``    ``name T0 T1 .. Tn  (9 coefficients per range)``
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .mechanism import NASA
from .species import SpeciesRegistry
from .thermo_sources import ThermoSource


@dataclass(frozen=True)
class PhotolysisReaction:
    reactant: str
    products: tuple
    wl_min: float          # nm, start of the integration window
    wl_max: float


def read_photolysis_reactions(path, registry: SpeciesRegistry | None = None) -> list:
    out = []
    for n, ln in enumerate(Path(path).read_text().splitlines(), 1):
        s = ln.split("#")[0].strip()
        if not s:
            continue
        try:
            eq, win = s.rsplit(None, 2)[0], s.rsplit(None, 2)[1:]
            left, right = (x.strip() for x in eq.split("=>"))
            rxn = PhotolysisReaction(left, tuple(p.strip() for p in right.split(" + ")),
                                     float(win[0]), float(win[1]))
        except ValueError:
            raise ValueError(f"{path}:{n}: cannot parse '{ln.strip()}'") from None
        if not 1 <= len(rxn.products) <= 3:
            raise ValueError(f"{path}:{n}: a channel needs 1 to 3 products")
        if registry is not None:
            for nm in (rxn.reactant, *rxn.products):
                if nm not in registry:
                    raise ValueError(f"{path}:{n}: species '{nm}' has no adjacency list")
        out.append(rxn)
    return out


def read_photolysis_thermo(path) -> dict:
    out = {}
    for n, ln in enumerate(Path(path).read_text().splitlines(), 1):
        s = ln.split("#")[0].split()
        if not s:
            continue
        nums = np.array([float(x) for x in s[1:]])
        for nr in range(1, 5):                                   # nr = number of ranges
            if nums.size == (nr + 1) + 9 * nr:
                out[s[0]] = NASA(nums[:nr + 1], nums[nr + 1:].reshape(nr, 9))
                break
        else:
            raise ValueError(f"{path}:{n}: '{s[0]}' has {nums.size} numbers; expected (n+1) temperatures "
                             "and 9 coefficients per range")
    return out


def load_photolysis(directory) -> tuple:
    """-> (ThermoSource named 'photolysis', list of PhotolysisReaction)."""
    d = Path(directory)
    reg = SpeciesRegistry.from_file(d / "photolysis_species.txt")
    reactions = read_photolysis_reactions(d / "photolysis_reactions.dat", reg)
    return ThermoSource("photolysis", read_photolysis_thermo(d / "photolysis_thermo.dat"), reg), reactions
