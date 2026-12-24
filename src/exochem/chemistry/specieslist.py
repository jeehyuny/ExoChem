"""The species list, written from the mechanism sources instead of read from a hand-made file.

A model contains every species of the RMG YAML (its adjacency file), of the manual YAML and of the
photolysis reactions (reactants and products).  A molecule found in several sources is one species, named after
the first source that has it (RMG, then manual, then photolysis).

Names: those of the files.

A species is identified by its molecular graph and by its name; it has no number.  Its place in the list (the
order RMG, manual, photolysis) is its column in the density table.

Every species is solved in full (class X), starts at zero for ``imode 1``, has no extra flux, and its lower
boundary is held at the thermochemical-equilibrium abundance (lower boundary type 1).
"""
from __future__ import annotations

from pathlib import Path

from .photolysis import load_photolysis
from .species import Adjacency, SpeciesRegistry, UnknownSpecies, read_adjacency_blocks

HEADER = ("Name\tType\tMolecular Mass\tInitial Mixing Ratio\tUpper Boundary Flux Beside Escape (Upwards)"
          "\tLower Boundary Type\tDry Deposition Velocity\tLower Boundary Flux (Upwards)\t")


def _bare(label: str) -> str:
    import re
    return re.sub(r"\(\d+\)$", "", label)


def build_species(rmg_species, manual_species, photolysis_dir):
    """-> [(name, position, Adjacency, source)] in list order; ``position`` counts from 1 (the density-table column + 1)."""
    phot, ph_reactions = load_photolysis(photolysis_dir)
    reg = phot.registry

    candidates = []                                            # (name, adjacency, source) in priority order
    if rmg_species:
        candidates += [(_bare(lab), a, "rmg") for lab, a in read_adjacency_blocks(rmg_species)]
    if manual_species:
        candidates += [(lab, a, "manual") for lab, a in read_adjacency_blocks(manual_species)]
    used = []
    for r in ph_reactions:
        for nm in (r.reactant, *r.products):
            if nm not in used:
                used.append(nm)
    candidates += [(nm, reg.adjacency(nm), "photolysis") for nm in used]

    book = SpeciesRegistry()
    kept = []
    for name, adj, src in candidates:
        try:
            book.resolve(adj, allow_skeleton=False)            # already there under another source
            continue
        except UnknownSpecies:
            pass
        if name in book:
            raise ValueError(f"two different molecules are both called '{name}' (second one from the {src} files)")
        book.add(name, adj)
        kept.append((name, adj, src))

    return [(name, i, adj, src) for i, (name, adj, src) in enumerate(kept, start=1)]


def write_species_list(species, path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        f.write(HEADER + "\n")
        for name, number, adj, _ in species:
            f.write(f"{name}\tX\t{adj.mass_amu():.4f}\t0\t0\t1\t0\t0\t\n")
    return p


def ensure_species_list(cfg):
    """-> ``(path, graphs)``: the species list of the run, ``paths.species_list`` (default ``<out_dir>/Species.dat``).

    * The file exists: it is used as it is, so classes (X solved, C constant, F fast) and boundary conditions can be
      edited by hand.  ``graphs`` is ``None``; the molecular graphs are looked up by name in the mechanism files.
      A warning says so if the file no longer matches the species of the mechanism files.
    * It does not exist: it is written from the species of the RMG YAML, the manual YAML and the
      photolysis reactions, every species solved with its lower boundary at thermochemical equilibrium.
    """
    import warnings

    p = cfg.paths
    path = cfg.path(p.species_list) if p.species_list else cfg.out_dir / "Species.dat"
    have_sources = bool(p.rmg_yaml or p.manual_yaml)

    def from_sources():
        return build_species(cfg.path(p.rmg_species) if p.rmg_species else None,
                             cfg.path(p.manual_species) if p.manual_species else None, cfg.path(p.photolysis_dir))

    if path.exists():
        if have_sources:
            listed = {line.split()[0] for line in path.read_text().splitlines()[1:] if line.strip()}
            wanted = {name for name, *_ in from_sources()}
            if listed != wanted:
                only_list, only_src = sorted(listed - wanted), sorted(wanted - listed)
                warnings.warn(f"{path} does not match the species of the mechanism files (only in the list: "
                              f"{only_list[:6]}; only in the mechanism: {only_src[:6]}); delete it to write a new one")
        return path, None
    if not have_sources:
        raise ValueError(f"{path} does not exist and no mechanism files are given to build a species list from")
    species = from_sources()
    write_species_list(species, path)
    return path, {n: adj for _, n, adj, _ in species}
