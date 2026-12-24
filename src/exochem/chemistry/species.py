"""Species identity from RMG adjacency lists.

A species is identified by its molecular graph, not by a number or a label.  The graph has one
node per atom (element, unpaired electrons ``u``, lone pairs ``p``, charge ``c``) and one edge per
bond (order S, D, T, B...), plus the spin multiplicity.  Two adjacency lists describe the same
species when their graphs are isomorphic, whatever the order of the atoms or the labels used.
This separates isomers (CH3O / CH2OH, HCN / HNC) and electronic states (O / O(1D), CH2 triplet /
singlet) without any bookkeeping of numbers.

Matching has two levels:

``strict``
    node properties and bond orders must agree.
``skeleton``
    only the elements, the connectivity (hydrogens included) and the multiplicity must agree.  This
    absorbs different Lewis/resonance structures of one molecule (NO2, O3, ...) but still separates
    isomers and spin states.

:class:`SpeciesRegistry` holds the named species of one model and resolves any adjacency list to
its name, using the strict level first and the skeleton level as a fallback.  A species that
matches nothing, or more than one entry, raises an error.

Adjacency format (RMG)::

    CH4O2                         # optional label (first line, anything without a leading digit)
    multiplicity 2                # optional; default = number of unpaired electrons + 1
    1 C u0 p0 c0 {2,S} {3,S}
    2 O u1 p2 c0 {1,S}
    ...
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_ATOMIC_MASS = {"H": 1.00794, "He": 4.002602, "C": 12.0107, "N": 14.0067, "O": 15.9994, "Ne": 20.1797,
                "S": 32.065, "Cl": 35.453, "Ar": 39.948, "F": 18.998403, "Si": 28.0855, "P": 30.973762}
_ATOM = re.compile(r"^\s*(\d+)\s+(?:\*\d+\s+)?([A-Z][a-z]?)\s+(.*)$")
_BOND = re.compile(r"\{(\d+),\s*([A-Za-z0-9.]+)\}")


@dataclass(frozen=True)
class Atom:
    element: str
    u: int = 0       # unpaired electrons
    p: int = 0       # lone pairs
    c: int = 0       # formal charge


@dataclass
class Adjacency:
    """A parsed adjacency list: ``atoms[i]`` and ``bonds[i]`` = {neighbour index: bond order}."""
    atoms: list
    bonds: list
    multiplicity: int
    label: str | None = None
    _sig: tuple | None = field(default=None, repr=False, compare=False)

    # ---- parsing -----------------------------------------------------------
    @classmethod
    def parse(cls, text: str, label: str | None = None) -> "Adjacency":
        multiplicity = None
        rows = []
        for raw in text.splitlines():
            line = raw.split("//")[0].strip()
            if not line:
                continue
            if line.lower().startswith("multiplicity"):
                multiplicity = int(line.split()[1])
                continue
            m = _ATOM.match(line)
            if m is None:
                if label is None and not line[0].isdigit():
                    label = line
                    continue
                raise ValueError(f"cannot read adjacency line: '{raw}'")
            idx, el, rest = int(m.group(1)), m.group(2), m.group(3)
            props = dict(u=0, p=0, c=0)
            for key, val in re.findall(r"\b([upc])(\+?-?\d+)", rest.split("{")[0]):
                props[key] = int(val)
            rows.append((idx, Atom(el, props["u"], props["p"], props["c"]), _BOND.findall(rest)))
        if not rows:
            raise ValueError("empty adjacency list")
        index = {idx: i for i, (idx, _, _) in enumerate(rows)}
        if len(index) != len(rows):
            raise ValueError("duplicate atom numbers in adjacency list")
        atoms = [a for _, a, _ in rows]
        bonds = [dict() for _ in rows]
        for i, (_, _, bl) in enumerate(rows):
            for j_str, order in bl:
                j = index[int(j_str)]
                if bonds[i].get(j, order) != order or bonds[j].get(i, order) != order:
                    raise ValueError(f"inconsistent bond {rows[i][0]}-{j_str}")
                bonds[i][j] = order
                bonds[j][i] = order
        if multiplicity is None:
            multiplicity = sum(a.u for a in atoms) + 1
        return cls(atoms, bonds, multiplicity, label)

    def to_text(self) -> str:
        """The adjacency list in RMG's text format (atoms numbered from 1)."""
        out = [f"multiplicity {self.multiplicity}"]
        for i, a in enumerate(self.atoms):
            bonds = "".join(f" {{{j + 1},{o}}}" for j, o in sorted(self.bonds[i].items()))
            out.append(f"{i + 1} {a.element} u{a.u} p{a.p} c{'+' if a.c > 0 else ''}{a.c}{bonds}")
        return "\n".join(out)

    def mass_amu(self) -> float:
        """Molecular mass [amu] from the elements of the graph."""
        try:
            return sum(_ATOMIC_MASS[a.element] for a in self.atoms)
        except KeyError as e:
            raise ValueError(f"no atomic mass for element {e}") from None

    @property
    def formula(self) -> str:
        n: dict = {}
        for a in self.atoms:
            n[a.element] = n.get(a.element, 0) + 1
        order = ["C", "H"] + sorted(k for k in n if k not in ("C", "H"))
        return "".join(f"{k}{n[k] if n[k] > 1 else ''}" for k in order if k in n)

    # ---- comparison --------------------------------------------------------
    def _node(self, i: int, strict: bool):
        a = self.atoms[i]
        return (a.element, a.u, a.p, a.c) if strict else (a.element,)

    def _edge(self, i: int, j: int, strict: bool):
        return self.bonds[i][j] if strict else "-"

    def colors(self, strict: bool, rounds: int = 3) -> list:
        """Weisfeiler-Lehman style colours: each atom described by its own properties and, repeatedly,
        by its neighbours' descriptions.  Plain strings, so they can be compared between graphs."""
        col = [repr(self._node(i, strict)) for i in range(len(self.atoms))]
        for _ in range(rounds):
            col = [repr((col[i], sorted((self._edge(i, j, strict), col[j]) for j in self.bonds[i])))
                   for i in range(len(col))]
        return col

    def signature(self, strict: bool) -> tuple:
        """Isomorphism invariant used to bucket candidates before the exact test."""
        return (self.multiplicity, tuple(sorted(self.colors(strict))))

    def same_as(self, other: "Adjacency", strict: bool = True) -> bool:
        if self.multiplicity != other.multiplicity or len(self.atoms) != len(other.atoms):
            return False
        if self.signature(strict) != other.signature(strict):
            return False
        return _isomorphic(self, other, strict)


def _isomorphic(a: Adjacency, b: Adjacency, strict: bool) -> bool:
    n = len(a.atoms)
    ka, kb = a.colors(strict), b.colors(strict)
    if sorted(ka) != sorted(kb):
        return False
    order = sorted(range(n), key=lambda i: (ka.count(ka[i]), -len(a.bonds[i])))
    mapping: dict = {}
    used: set = set()

    def extend(k: int) -> bool:
        if k == n:
            return True
        i = order[k]
        for j in range(n):
            if j in used or kb[j] != ka[i] or len(b.bonds[j]) != len(a.bonds[i]):
                continue
            ok = True
            for ni, order_i in a.bonds[i].items():
                if ni in mapping:
                    nj = mapping[ni]
                    if nj not in b.bonds[j] or b._edge(j, nj, strict) != a._edge(i, ni, strict):
                        ok = False
                        break
            if ok:
                mapping[i] = j
                used.add(j)
                if extend(k + 1):
                    return True
                del mapping[i]
                used.discard(j)
        return False

    return extend(0)


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------
def read_adjacency_blocks(path: str | Path) -> list:
    """Read a file of adjacency lists separated by blank lines; the first line of each block is the
    name (RMG ``CH4(4)`` labels included).  -> list of (name, Adjacency)."""
    out = []
    for block in re.split(r"\n\s*\n", Path(path).read_text().strip()):
        lines = [l for l in block.splitlines() if l.strip()]
        if not lines:
            continue
        name = lines[0].strip()
        out.append((name, Adjacency.parse("\n".join(lines[1:]), label=name)))
    return out


class AmbiguousSpecies(ValueError):
    pass


class UnknownSpecies(KeyError):
    pass


class SpeciesRegistry:
    """The named species of a model, resolved by molecular graph."""

    def __init__(self):
        self._entries: dict = {}          # name -> Adjacency

    def __len__(self):
        return len(self._entries)

    def __contains__(self, name):
        return name in self._entries

    def names(self) -> list:
        return list(self._entries)

    def adjacency(self, name: str) -> Adjacency:
        return self._entries[name]

    def add(self, name: str, adj: Adjacency) -> None:
        """Register a species.  Refuses a name that is taken, and a graph that is already registered
        under another name (two names for one species would split its chemistry)."""
        if name in self._entries:
            raise ValueError(f"species name '{name}' is registered twice")
        for other, o in self._entries.items():
            if adj.same_as(o, strict=True):
                raise ValueError(f"'{name}' and '{other}' have the same molecular graph")
        self._entries[name] = adj

    @classmethod
    def from_file(cls, path: str | Path) -> "SpeciesRegistry":
        reg = cls()
        for name, adj in read_adjacency_blocks(path):
            reg.add(name, adj)
        return reg

    def resolve(self, adj: Adjacency, allow_skeleton: bool = True):
        """-> (name, level) with level 'strict' or 'skeleton'."""
        for level, strict in (("strict", True), ("skeleton", False)):
            if level == "skeleton" and not allow_skeleton:
                break
            hits = [n for n, o in self._entries.items() if adj.same_as(o, strict=strict)]
            if len(hits) == 1:
                return hits[0], level
            if len(hits) > 1:
                raise AmbiguousSpecies(f"{adj.label or adj.formula} matches {hits} at the {level} level")
        raise UnknownSpecies(f"{adj.label or adj.formula} ({adj.formula}, multiplicity {adj.multiplicity}) "
                             "is not in the species registry")
