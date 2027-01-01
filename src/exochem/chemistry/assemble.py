"""Assemble the model's chemistry from its three mechanism sources and the species list.

Sources, in priority order: the RMG-generated YAML (with its adjacency-list file), the manual YAML (with its own
adjacency lists) and the photolysis files (photolysis reactions, adjacency lists and thermo).  Species are identified by
molecular graph, never by name or number: every species-list row is mapped to its graph (numbers up to 111 through the
EPACRIS dictionary, higher numbers through their name), and every species of every source is mapped back to a row of
the species list by graph.  Reactions with a species that is not in the species list are left out.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .photolysis import load_photolysis
from .mechanism import NASA, Reaction, load_mechanism
from .species import Adjacency, SpeciesRegistry, UnknownSpecies, read_adjacency_blocks
from .thermo_sources import ThermoSource, merge_thermo



@dataclass
class ThermalReaction:
    kind: str                  # 'G' RMG YAML, 'U' manual YAML
    index: int                 # 1-based position in its YAML file
    reactants: tuple           # species-list numbers
    products: tuple
    rx: Reaction
    efficiencies: dict = field(default_factory=dict)   # species number -> third-body efficiency (listed ones only)


@dataclass
class PhotolysisRow:
    number: int                # 1-based line in photolysis_reactions.dat
    reactant: int              # species-list numbers (0 = none)
    products: tuple
    wl_min: int
    wl_max: int
    n_channels: int
    channel: int               # 1-based position among the channels of this reactant


@dataclass
class Assembly:
    thermo: dict = field(default_factory=dict)            # species number -> NASA
    thermo_source: dict = field(default_factory=dict)     # species number -> 'rmg' | 'manual' | 'photolysis'
    thermo_label: dict = field(default_factory=dict)      # species number -> name used in that source
    reactions: list = field(default_factory=list)         # ThermalReaction
    photolysis: list = field(default_factory=list)        # PhotolysisRow (only those that can run)
    photolysis_all: list = field(default_factory=list)    # every row of the file, in order
    report: dict = field(default_factory=dict)
    names: dict = field(default_factory=dict)             # species number -> species-list name
    graphs: dict = field(default_factory=dict)            # species number -> Adjacency
    xs_files: dict = field(default_factory=dict)          # species number -> cross-section file name

    def photolysis_table(self) -> np.ndarray:
        """``(n_rows, 8)`` integer table of the photolysis reactions: reactant, three products, wavelength window, channel; zeros for rows that cannot run."""
        t = np.zeros((len(self.photolysis_all), 8), dtype=int)
        ok = {p.number for p in self.photolysis}
        for p in self.photolysis_all:
            if p.number in ok:
                t[p.number - 1] = [p.reactant, *(list(p.products) + [0] * 3)[:3], p.wl_min, p.wl_max, p.n_channels, p.channel]
        return t


def _bare(label: str) -> str:
    return re.sub(r"\(\d+\)$", "", label)


def overlapping_reactions(reactions) -> list:
    """Reactions given by both the RMG and the manual mechanism, as ``[(rmg indices, manual indices, equation)]``.

    Two reactions overlap if they join the same species, written in either direction.  Both are kept and their rates
    add.  That is right for two channels (for example with and without a third body), and counts twice otherwise.
    """
    groups = {}
    for t in reactions:
        key = tuple(sorted((tuple(sorted(t.reactants)), tuple(sorted(t.products)))))
        groups.setdefault(key, []).append(t)
    out = []
    for group in groups.values():
        rmg = [t for t in group if t.kind == "G"]
        manual = [t for t in group if t.kind == "U"]
        if rmg and manual:
            out.append(([t.index for t in rmg], [t.index for t in manual], manual[0].rx.equation))
    return out


def species_graphs(rows, photolysis_registry, rmg_adj, manual_adj):
    """-> {number: Adjacency} for the species-list rows ``rows = [(name, number), ...]``, resolved by name:
    RMG species file first, then the manual one, then the photolysis species."""
    rmg_by_name = {}
    for lab, a in rmg_adj.items():
        rmg_by_name.setdefault(_bare(lab), a)
    out = {}
    for name, num in rows:
        if name in rmg_by_name:
            out[num] = rmg_by_name[name]
        elif name in manual_adj:
            out[num] = manual_adj[name]
        elif name in photolysis_registry:
            out[num] = photolysis_registry.adjacency(name)
        else:
            raise ValueError(f"species '{name}' is in none of the mechanism sources (RMG, manual, photolysis), so its molecular graph is unknown. "
                             f"If you removed it from the mechanism, delete it from the species list (or delete the list, "
                             f"<out_dir>/Species.dat, so that it is written again).")
    return out


def assemble(species_rows, rmg_yaml, rmg_species, manual_yaml, manual_species, photolysis_dir, graphs=None) -> Assembly:
    """``species_rows`` = [(name, number), ...] of the species list.  ``graphs`` = {number: Adjacency} when the list
    was generated from the mechanism files; otherwise the graphs are resolved from the species names."""
    phot, ph_reactions = load_photolysis(photolysis_dir)
    rmg_adj = dict(read_adjacency_blocks(rmg_species))
    manual_adj = dict(read_adjacency_blocks(manual_species))
    rmg = load_mechanism(rmg_yaml)
    manual = load_mechanism(manual_yaml)
    asm = Assembly()

    if graphs is None:
        graphs = species_graphs(species_rows, phot.registry, rmg_adj, manual_adj)
    asm.names = {num: name for name, num in species_rows}
    asm.graphs = dict(graphs)
    book = SpeciesRegistry()                                   # species-list numbers (as text) by graph
    for _, num in species_rows:
        book.add(str(num), graphs[num])                        # refuses two numbers for one molecule

    def number_of(adj: Adjacency):
        try:
            return int(book.resolve(adj, allow_skeleton=False)[0])
        except UnknownSpecies:
            return None

    # ---- thermodynamics: RMG, then manual, then photolysis ----------------------------------------
    def source(name, mech, adjs):
        th = {lab: s.thermo for lab, s in mech.species.items() if s.thermo is not None and lab in adjs}
        reg = SpeciesRegistry()
        for lab in th:
            reg.add(lab, adjs[lab])
        return ThermoSource(name, th, reg)

    merged = merge_thermo([source("rmg", rmg, rmg_adj), source("manual", manual, manual_adj), phot])
    missing = []
    for name, num in species_rows:
        try:
            label, nasa, src = merged.lookup(graphs[num])
        except UnknownSpecies:
            missing.append(name)
            continue
        asm.thermo[num], asm.thermo_source[num], asm.thermo_label[num] = nasa, src, label
    asm.report["no thermo"] = missing
    asm.report["name/graph warnings"] = []

    # ---- thermal reactions ------------------------------------------------------------------------
    def convert(kind, mech, adjs):
        to_num = {lab: number_of(adjs[lab]) for lab in mech.species if lab in adjs}
        kept = dropped = too_big = 0
        for rx in mech.reactions:
            r = [to_num.get(s) for s in rx.reactants]
            p = [to_num.get(s) for s in rx.products]
            if None in r or None in p:
                dropped += 1
                continue
            if len(r) > 3 or len(p) > 3:
                too_big += 1
                continue
            efficiencies = {to_num[s]: v for s, v in rx.efficiencies.items() if to_num.get(s) is not None}
            if rx.has_third_body and rx.default_efficiency == 0.0 and not efficiencies:
                warnings.warn(f"reaction '{rx.equation}': its collision partner is not in the species list, so its rate is zero")
            asm.reactions.append(ThermalReaction(kind, rx.index, tuple(r), tuple(p), rx, efficiencies))
            kept += 1
        return kept, dropped, too_big

    asm.report["rmg reactions kept/dropped/too large"] = convert("G", rmg, rmg_adj)
    asm.report["manual reactions kept/dropped/too large"] = convert("U", manual, manual_adj)
    overlap = overlapping_reactions(asm.reactions)
    asm.report["reactions in both rmg and manual"] = overlap
    if overlap:
        listed = "; ".join(f"{eq} (rmg-{', rmg-'.join(map(str, g))}, manual-{', manual-'.join(map(str, u))})"
                           for g, u, eq in overlap)
        warnings.warn(f"{len(overlap)} reaction(s) are in both the RMG and the manual mechanism; both are used and their "
                      f"rates add: {listed}")
    asm.report["reactions with specific collision efficiencies"] = sum(
        1 for t in asm.reactions if t.rx.efficiencies)

    # ---- photolysis -------------------------------------------------------------------------------
    per = {}
    for r in ph_reactions:
        per[r.reactant] = per.get(r.reactant, 0) + 1
    seen = {}
    for i, r in enumerate(ph_reactions, start=1):
        seen[r.reactant] = seen.get(r.reactant, 0) + 1
        nums = [number_of(phot.registry.adjacency(x)) for x in (r.reactant, *r.products)]
        row = PhotolysisRow(i, nums[0] or 0, tuple(n or 0 for n in nums[1:]), int(r.wl_min), int(r.wl_max),
                            per[r.reactant], seen[r.reactant])
        asm.photolysis_all.append(row)
        if None not in nums:
            asm.photolysis.append(row)
    # the cross-section file of a molecule is found by structure, whatever the mechanism calls it
    dictionary = Path(photolysis_dir) / "cross_section_species.txt"
    if dictionary.exists():
        files = SpeciesRegistry()
        for stem, adj in read_adjacency_blocks(dictionary):
            files.add(stem, adj)
        for row in asm.photolysis:
            try:
                asm.xs_files[row.reactant] = str(files.resolve(graphs[row.reactant], allow_skeleton=False)[0])
            except UnknownSpecies:
                pass                                           # no entry: the species-list name is used
    asm.report["photolysis rows usable/total"] = (len(asm.photolysis), len(asm.photolysis_all))
    return asm


def read_species_rows(path) -> list:
    """[(name, number)] from a species-list file (the number of a species is its position unless the file has numbers)."""
    from ..io.tables import load_species
    t = load_species(path)
    return list(zip(t.name, (int(s) for s in t.std)))
