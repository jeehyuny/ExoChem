"""Merge thermodynamic data from several sources, identifying species by molecular graph.

Sources are given in priority order (RMG YAML, then manual YAML, then the photolysis table).  A species is
taken from the first source that has thermo for it; the same molecule appearing in a later source under
any name is recorded as *shadowed* and not used.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .mechanism import NASA
from .species import Adjacency, SpeciesRegistry, UnknownSpecies


@dataclass
class ThermoSource:
    name: str                        # for messages, e.g. "rmg", "manual", "photolysis"
    thermo: dict                     # label -> NASA
    registry: SpeciesRegistry        # label -> Adjacency (every label with thermo must be present)


@dataclass
class MergedThermo:
    registry: SpeciesRegistry = field(default_factory=SpeciesRegistry)
    thermo: dict = field(default_factory=dict)        # label -> NASA
    source: dict = field(default_factory=dict)        # label -> name of the source it came from
    shadowed: list = field(default_factory=list)      # (label, source, label_used, source_used)

    def lookup(self, adj: Adjacency):
        """-> (label, NASA, source) for the molecule ``adj``; raises UnknownSpecies if no source has it."""
        name, _ = self.registry.resolve(adj, allow_skeleton=False)
        return name, self.thermo[name], self.source[name]


def merge_thermo(sources) -> MergedThermo:
    out = MergedThermo()
    for src in sources:
        missing = [n for n in src.thermo if n not in src.registry]
        if missing:
            raise ValueError(f"source '{src.name}': thermo for {missing[:3]} has no adjacency list")
        for label, nasa in src.thermo.items():
            adj = src.registry.adjacency(label)
            try:
                used, _ = out.registry.resolve(adj, allow_skeleton=False)
            except UnknownSpecies:
                if label in out.registry:
                    raise ValueError(f"name '{label}' (source '{src.name}') is already used by a different "
                                     f"molecule from source '{out.source[label]}'") from None
                out.registry.add(label, adj)
                out.thermo[label] = nasa
                out.source[label] = src.name
            else:
                out.shadowed.append((label, src.name, used, out.source[used]))
    return out
