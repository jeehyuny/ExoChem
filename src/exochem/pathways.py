"""Trace the formation pathways of a species back through its precursors.

Starting from the target (say CS2) the net production of every reaction is listed.  Each producing reaction
has a *branching ratio* (its share of the production) and an *absolute flux* (its rate).  The reactants of
that reaction are the precursors; the same analysis is repeated for each precursor (CS, S, ...), and so on,
until a reservoir species, the depth limit, a cycle, or a negligible branch stops the trace.

Rates are taken at one pressure (interpolated in log pressure between the two bracketing layers, cm-3 s-1) or
integrated over the whole column (cm-2 s-1), from a converged ``Concentration.dat``.

Flux bookkeeping.  A reaction A + B -> X carries its full rate to *each* of its reactants, because both are
needed.  The flux of a deeper step is the flux entering the step times the branching ratio of the precursor's own
production, so absolute fluxes along a path are products of branching ratios times the root production.  When
several reactants are traced the same flux appears on more than one branch; ``follow: C`` (an element) traces
only the reactants that carry that element and so gives one chain per branch, e.g. CS2 <- CS <- ... for carbon.
The flux through a cycle (CS2 -> CS -> CS2) is shown but not followed further.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .chemistry.network import reaction_label
from .config import Config
from .model import Model
from .sensitivity import _name, locate, resolve_species, species_names

_ELEMENT = re.compile(r"([A-Z][a-z]?)(\d*)")


def _elements(follow) -> tuple:
    """``"C,S"``, ``["C", "S"]`` or ``""`` -> ``("C", "S")``."""
    if not follow:
        return ()
    items = follow.replace(",", " ").split() if isinstance(follow, str) else follow
    return tuple(str(e).strip() for e in items if str(e).strip())


def element_counts(name: str) -> dict:
    """Atoms per element of a species name such as ``CS2``, ``H2CS``, ``1CH2`` (leading digits are spin labels)."""
    s = re.sub(r"^\d+", "", name.replace("_", ""))
    out: dict = {}
    for el, n in _ELEMENT.findall(s):
        out[el] = out.get(el, 0) + (int(n) if n else 1)
    return out


@dataclass
class Step:
    """One producing reaction of a node."""
    label: str                  # "G1689"
    equation: str               # written in the direction in which the reaction proceeds
    rate: float                 # contribution to the production of the node species
    fraction: float             # branching ratio = rate / total production of the node species
    flux: float                 # absolute flux that this step passes on to the root
    children: list = field(default_factory=list)      # traced precursors: list[Node]


@dataclass
class Node:
    species: str
    production: float
    loss: float
    note: str = ""              # "reservoir", "cycle", "depth limit", ...
    steps: list = field(default_factory=list)         # list[Step]
    omitted: float = 0.0        # production in branches below ``min_fraction``
    budget: dict | None = None  # non-reaction terms: transport, condensation, rain-out (+ source, - sink)


# ---------------------------------------------------------------------------
class Tracer:
    def __init__(self, model: Model, state, J, *, pressure_pa: float, column: bool = False):
        self.model, self.column, self.p0 = model, column, pressure_pa
        net = model.network
        nl, nsp = model.atm.nlayer, model.nsp
        xx = np.asarray(model.full_density(state))
        x = np.concatenate([xx, np.ones((nl, 1))], axis=1)
        rf = net.kf * x[:, net.react[:, 0]] * x[:, net.react[:, 1]] * x[:, net.react[:, 2]]
        rr = net.kr * x[:, net.prod[:, 0]] * x[:, net.prod[:, 1]] * x[:, net.prod[:, 2]]
        rates = [rf - rr]
        react, prod = [net.react], [net.prod]
        if net.n_photo:
            rates.append(np.asarray(J) * x[:, net.p_react])
            pad = np.full((net.n_photo, 2), nsp)
            react.append(np.concatenate([net.p_react[:, None], pad], axis=1))
            prod.append(net.p_prod)
        rates = np.concatenate(rates, axis=1)                   # (nl, n_reactions)
        self.react, self.prod = np.concatenate(react), np.concatenate(prod)
        self.label = [reaction_label(k, n) for k, n in zip(net.kind, net.std)] + [reaction_label("P", n) for n in net.p_std]
        self.nsp = nsp

        if column:                                              # cm-3 s-1 -> cm-2 s-1
            dz = np.broadcast_to(np.asarray(model.atm.thickl, float), (nl,))     # layer thickness [cm], scalar or per layer
            self.r = (rates * dz[:, None]).sum(axis=0)
            self.unit = "cm-2 s-1"
        else:
            a, b, w = locate(model.atm.pl, pressure_pa)
            self.r = w * rates[a] + (1 - w) * rates[b]
            self.unit = "cm-3 s-1"
        self.xx, self.MM = xx, model.atm.MM
        self._budget_terms(state, J, rates)

    def _budget_terms(self, state, J, rates):
        """Transport, condensation and rain-out of every solved species at the level (or column) of the rates.

        Each is signed: positive adds the species there, negative removes it.  Condensation is what the model's
        chemical source holds beyond the reactions and the rain-out, so it includes evaporation and exchange with
        droplets; for the species exchanging with droplets it is taken from the balance, which assumes a converged
        state.  At the lowest layer the transport of a species with a fixed mixing ratio includes what the
        surface supplies or takes up.
        """
        model = self.model
        model.update_transport(state)
        low, dia, upp, src = (np.asarray(a) for a in model._tr)
        y = np.asarray(state.y)
        cols = np.asarray(model.kinetics.lay.xcols)
        source = np.asarray(model.kinetics.source(y, np.asarray(state.c), np.asarray(state.f), J,
                                                  model.rain, model.tcond, model.nsat))
        nu = np.zeros((rates.shape[1], self.nsp + 1))            # net stoichiometry, last slot = padding
        row = np.arange(rates.shape[1])
        for s in range(3):
            np.add.at(nu, (row, self.prod[:, s]), 1)
            np.add.at(nu, (row, self.react[:, s]), -1)
        reactions = (rates @ nu)[:, cols]

        lay = model.kinetics.lay
        water = y[:, lay.water_x] if lay.water_x >= 0 else np.zeros(len(y))
        rain = -y * np.asarray(model.rain)[:, cols] * water[:, None] * np.asarray(model.kinetics.rain_mask)
        for p in (lay.droplet_x, lay.dwater_x):
            if p >= 0:
                rain[:, p] -= np.asarray(model.kinetics.aerosol)[:, 4] * y[:, p]

        transport = dia * y + src
        transport[1:] += low[1:] * y[:-1]
        transport[:-1] += upp[:-1] * y[1:]
        fixed = np.asarray(model.fixed)
        transport[0, fixed] = -source[0, fixed]

        condensation = source - reactions - rain
        # Exchange with droplets is a tiny difference of large numbers that the digits of a saved state cannot
        # reproduce, so for the species in it, it is what closes the steady-state balance.
        if lay.droplet_x >= 0:
            exchanged = [lay.acid_x, lay.droplet_x] + ([lay.water_x, lay.dwater_x] if lay.dwater_x >= 0 else [])
            condensation[:, exchanged] = -(reactions + transport + rain)[:, exchanged]
        terms = {"transport": transport, "condensation": condensation, "rain-out": rain}
        if self.column:
            dz = np.broadcast_to(np.asarray(model.atm.thickl, float), (len(y),))[:, None]
            terms = {k: (v * dz).sum(axis=0) for k, v in terms.items()}
        else:
            a, b, w = locate(model.atm.pl, self.p0)
            terms = {k: w * v[a] + (1 - w) * v[b] for k, v in terms.items()}
        # rounding left over from subtracting the reactions is not condensation
        scale = np.abs(self.r) @ np.abs(nu[:, cols])
        terms["condensation"] = np.where(np.abs(terms["condensation"]) > 1e-9 * scale, terms["condensation"], 0.0)
        self._terms = {int(c) + 1: {k: float(v[j]) for k, v in terms.items()} for j, c in enumerate(cols)}

    def budget(self, std: int) -> dict | None:
        """``{"transport", "condensation", "rain-out"}`` of species ``std``; None if it is not a solved species."""
        return self._terms.get(std)

    # ---- helpers ---------------------------------------------------------
    def name(self, std: int) -> str:
        return _name(self.model, std)

    def mixing_ratio(self, std: int) -> float:
        n, mm = self.xx[:, std - 1], self.MM
        if self.column:
            dz = np.broadcast_to(np.asarray(self.model.atm.thickl, float), n.shape)
            return float((n * dz).sum() / (mm * dz).sum())
        a, b, w = locate(self.model.atm.pl, self.p0)
        return float((w * n[a] + (1 - w) * n[b]) / (w * mm[a] + (1 - w) * mm[b]))

    def _side(self, cols) -> str:
        return " + ".join(self.name(int(c) + 1) for c in cols if c != self.nsp) or "?"

    def contrib(self, std: int) -> np.ndarray:
        """Net rate at which each reaction makes (+) or removes (-) species ``std`` [per unit volume or column]."""
        cache = self.__dict__.setdefault("_contrib", {})
        if std not in cache:
            c = std - 1
            nu = (self.prod == c).sum(axis=1) - (self.react == c).sum(axis=1)
            cache[std] = nu * self.r
        return cache[std]

    def totals(self, std: int):
        """``(total production, total loss)`` of species ``std`` by chemistry."""
        c = self.contrib(std)
        return float(c[c > 0].sum()), float(-c[c < 0].sum())

    def _describe(self, i: int):
        """``(sources, targets, equation)`` of reaction ``i`` as it actually runs (a negative net rate runs backwards)."""
        forward = self.r[i] > 0
        src, dst = (self.react[i], self.prod[i]) if forward else (self.prod[i], self.react[i])
        hv = " + hv" if self.label[i].startswith("photolysis") else ""
        return ([int(x) for x in src if x != self.nsp], [int(x) for x in dst if x != self.nsp],
                f"{self._side(src)}{hv} -> {self._side(dst)}")

    def production(self, std: int):
        """Reactions that make ``std``: (index, rate, precursor columns, equation) sorted by rate; and the total loss."""
        contrib = self.contrib(std)
        made = np.where(contrib > 0)[0]
        out = []
        for i in made[np.argsort(-contrib[made])]:
            src, _dst, eq = self._describe(int(i))
            out.append((int(i), float(contrib[i]), src, eq))
        return out, self.totals(std)[1]

    def sinks(self, std: int):
        """Reactions that remove ``std``: (index, rate, product columns, equation) sorted by rate."""
        contrib = self.contrib(std)
        lost = np.where(contrib < 0)[0]
        out = []
        for i in lost[np.argsort(contrib[lost])]:
            _src, dst, eq = self._describe(int(i))
            out.append((int(i), float(-contrib[i]), dst, eq))
        return out


def _ignored(model, ignore) -> set:
    out = set()
    for sp_ in ignore:
        try:
            out.add(resolve_species(model, sp_))
        except ValueError:
            pass                                                  # not in this species list
    return out


def _carries_fn(tracer, follow, ignore_std):
    def carries(col: int) -> bool:
        if col + 1 in ignore_std:
            return False
        return any(element_counts(tracer.name(col + 1)).get(e, 0) for e in follow) if follow else True
    return carries


def trace(tracer: Tracer, root_std: int, *, follow=(), depth: int = 6, min_fraction: float = 0.02,
          stop_mixing_ratio: float = 1e-4, ignore=("H", "H2", "He")) -> Node:
    """Build the pathway tree of species ``root_std``."""
    model = tracer.model
    ignore_std = _ignored(model, ignore)
    root_prod, _ = tracer.production(root_std)
    root_flux = sum(p[1] for p in root_prod)
    if root_flux <= 0:
        raise ValueError(f"{tracer.name(root_std)} has no net chemical production at this pressure")
    follow = _elements(follow)
    if follow and not any(element_counts(tracer.name(root_std)).get(e, 0) for e in follow):
        raise ValueError(f"{tracer.name(root_std)} contains none of {', '.join(follow)}")

    carries = _carries_fn(tracer, follow, ignore_std)

    def build(std: int, flux_in: float, level: int, path: tuple, note: str = "") -> Node:
        prods, loss = tracer.production(std)
        total = sum(p[1] for p in prods)
        node = Node(tracer.name(std), total, loss, note, budget=tracer.budget(std))
        if note or total <= 0:
            return node
        for idx, rate, precursors, eq in prods:
            frac = rate / total
            flux = flux_in * frac
            if flux < min_fraction * root_flux:
                node.omitted += rate
                continue
            step = Step(tracer.label[idx], eq, rate, frac, flux)
            for col in precursors:
                if not carries(col):
                    continue
                s = col + 1
                if s in path or s == std:
                    child = Node(tracer.name(s), 0.0, 0.0, "cycle: already on this path")
                elif tracer.mixing_ratio(s) > stop_mixing_ratio:
                    child = Node(tracer.name(s), 0.0, 0.0, f"reservoir, mixing ratio {tracer.mixing_ratio(s):.1e}")
                elif level + 1 >= depth:
                    child = Node(tracer.name(s), 0.0, 0.0, "depth limit")
                else:
                    child = build(s, flux, level + 1, path + (s,))
                step.children.append(child)
            node.steps.append(step)
        return node

    return build(root_std, root_flux, 0, (root_std,))


# ---------------------------------------------------------------------------
def _fmt(x: float) -> str:
    return f"{x:.2e}"


def _balance(n: Node) -> str:
    """Production and loss by reactions, then the signed transport, condensation and rain-out."""
    text = f"production {_fmt(n.production)}, loss {_fmt(n.loss)}"
    for name, value in (n.budget or {}).items():
        text += f", {name} {f'{value:+.2e}' if value else '0'}"
    return text


def render(node: Node, unit: str, root_flux: float | None = None) -> str:
    """Text tree.  Each reaction line shows: branching ratio, rate, the flux it passes on to the root, the label."""
    root_flux = node.production if root_flux is None else root_flux
    lines = [f"{node.species}   {_balance(node)} {unit}"]

    def walk(n: Node, prefix: str):
        for k, st in enumerate(n.steps):
            last = k == len(n.steps) - 1 and not n.omitted
            lines.append(f"{prefix}{'└─' if last else '├─'} {100 * st.fraction:5.1f}%  {_fmt(st.rate)}   "
                         f"[{st.label}] {st.equation}")
            sub = prefix + ("   " if last else "│  ")
            for j, ch in enumerate(st.children):
                end = j == len(st.children) - 1
                tag = f" ({ch.note})" if ch.note else ""
                head = (f"{ch.species}{tag}" if not ch.steps and not ch.production else
                        f"{ch.species}   {_balance(ch)}")
                lines.append(f"{sub}{'└─' if end else '├─'} ◆ {head}")
                if ch.steps or ch.omitted:
                    walk(ch, sub + ("   " if end else "│  "))
        if n.omitted:
            lines.append(f"{prefix}└─ {100 * n.omitted / n.production:5.1f}%  {_fmt(n.omitted)}   (not traced: each branch passes less than the cut-off)")

    walk(node, "")
    return "\n".join(lines)


def paths(node: Node):
    """Every root-to-leaf chain as ``(flux, text)``, largest flux first; the flux is what the chain passes to the root."""
    out = []

    def walk(n: Node, chain: str):
        for st in n.steps:
            link = f"<-[{st.label} {100 * st.fraction:.0f}%]-"
            if not st.children:
                out.append((st.flux, f"{chain} {link} (no traced precursor)"))
            for ch in st.children:
                text = f"{chain} {link} {ch.species}"
                if ch.steps:
                    walk(ch, text)
                else:
                    out.append((st.flux, text + (f" [{ch.note}]" if ch.note else "")))

    walk(node, node.species)
    return sorted(out, key=lambda t: -t[0])


def graph(tree: Node):
    """Merge the tree into a species graph: ``nodes[name] = (kind, production, loss)`` and edges
    ``(precursor, product, label, equation, rate, fraction, flux)``; one edge per distinct reaction, ``flux`` being the
    most it passes on to the root."""
    nodes: dict = {}
    edges: dict = {}

    def kind_of(n: Node) -> str:
        if n.note.startswith("reservoir"):
            return "reservoir"
        if n.note.startswith("depth"):
            return "depth limit"
        return "intermediate"

    def walk(n: Node):
        old = nodes.get(n.species)
        if old is None or (n.steps and not old[3]):
            nodes[n.species] = (kind_of(n), n.production, n.loss, bool(n.steps))
        for st in n.steps:
            for ch in st.children:
                key = (ch.species, n.species, st.label)
                old = edges.get(key)
                edges[key] = (st.equation, st.rate, st.fraction, max(st.flux, old[3] if old else 0.0))
                if ch.species not in nodes:
                    nodes[ch.species] = (kind_of(ch), ch.production, ch.loss, bool(ch.steps))
                if ch.steps:
                    walk(ch)

    walk(tree)
    nodes[tree.species] = ("target", tree.production, tree.loss, True)
    return nodes, [(a, b, lab, *v) for (a, b, lab), v in edges.items()]


def build_graph(tracer: Tracer, tree: Node, *, follow=(), ignore=("H", "H2", "He"), stop_mixing_ratio: float = 1e-4,
                top: int = 3, min_share: float = 0.01):
    """Species graph for the figure: every traced species shows its ``top`` largest sources and ``top`` largest sinks.

    Returns ``nodes[name] = (kind, production, loss, expanded)`` and edges
    ``(precursor, product, label, equation, rate, share of the product's production, share of the precursor's loss)``."""
    follow = _elements(follow)
    carries = _carries_fn(tracer, follow, _ignored(tracer.model, ignore))
    tnodes, _ = graph(tree)
    std_of = {nm: resolve_species(tracer.model, nm) for nm in tnodes}
    nodes = {nm: (k, pr, lo, ex) for nm, (k, pr, lo, ex) in tnodes.items()}
    edges: dict = {}

    def add_species(std: int):
        nm = tracer.name(std)
        if nm not in nodes:
            pr, lo = tracer.totals(std)
            kind = "reservoir" if tracer.mixing_ratio(std) > stop_mixing_ratio else "other"
            nodes[nm] = (kind, pr, lo, False)
        return nm

    def add_edge(i: int, src: int, dst: int, eq: str):
        a, b = add_species(src), add_species(dst)
        if a == b:
            return
        pb, la = tracer.totals(dst)[0], tracer.totals(src)[1]
        cb, ca = tracer.contrib(dst)[i], tracer.contrib(src)[i]
        edges[(a, b, tracer.label[i])] = (eq, abs(float(tracer.r[i])), cb / pb if pb > 0 and cb > 0 else 0.0,
                                          -ca / la if la > 0 and ca < 0 else 0.0)

    for nm, (kind, _pr, _lo, _expanded) in list(tnodes.items()):
        if kind not in ("intermediate", "target"):               # reservoirs and depth-limit species are not expanded
            continue
        std = std_of[nm]
        for i, _rate, srcs, eq in tracer.production(std)[0][:top]:
            for c in srcs:
                if carries(c):
                    add_edge(i, c + 1, std, eq)
        for i, _rate, dsts, eq in tracer.sinks(std)[:top]:
            for c in dsts:
                if carries(c):
                    add_edge(i, std, c + 1, eq)
    nodes[tree.species] = ("target", tree.production, tree.loss, True)
    # drop arrows that are negligible for both the species they make and the one they remove
    return nodes, [(a, b, lab, *v) for (a, b, lab), v in edges.items() if max(v[2], v[3]) >= min_share]


def plot_pathways(nodes: dict, edges: list, target: str, unit: str, title: str, path, follow=(), top: int = 3, min_share: float = 0.01, dpi: int = 600) -> None:
    """Flow diagram of the pathway graph.  Boxes are species (target at the right, precursors to the left); arrows run
    from precursor to product, their width follows log10(rate) and their colour the followed element they carry.  Arrows
    carry short labels (reaction number, share of the product's production | share of the precursor's loss); the full
    reactions and rates are in a table below.  Each species contributes its ``top`` largest sources and sinks."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

    if not edges:
        return
    # layer = fewest arrows from the target, in either direction (precursors and products of the same layer share a column)
    dist = {target: 0}
    todo = [target]
    while todo:
        cur = todo.pop(0)
        for a, b, *_ in edges:
            for u, v in ((a, b), (b, a)):
                if v == cur and u not in dist:
                    dist[u] = dist[cur] + 1
                    todo.append(u)
    edges = [e for e in edges if e[0] in dist and e[1] in dist]
    if not edges:
        import warnings
        warnings.warn("pathways figure: no arrows left to draw")
        return
    layers: dict = {}
    for sp_, d in dist.items():
        layers.setdefault(d, []).append(sp_)
    flux_out = {sp_: sum(e[4] for e in edges if e[0] == sp_) + sum(e[4] for e in edges if e[1] == sp_) for sp_ in dist}
    order = {m: k for d, mem in layers.items() for k, m in enumerate(sorted(mem, key=lambda m: -flux_out[m]))}
    nbrs = {m: set() for m in dist}
    for a, b, *_ in edges:
        nbrs[a].add(b)
        nbrs[b].add(a)
    for _sweep in range(6):                       # order each column by the mean position of its neighbours (fewer crossings)
        for d in sorted(layers)[1:]:
            ypos = {m: (len(layers[dd]) - 1) / 2 - order[m] for dd in layers for m in layers[dd]}
            layers[d].sort(key=lambda m: -np.mean([ypos[n] for n in nbrs[m] if dist[n] != d] or [ypos[m]]))
            for k, m in enumerate(layers[d]):
                order[m] = k
    pos = {}
    for d, members in layers.items():
        for m in members:
            pos[m] = (-4.2 * d, (len(members) - 1) / 2 * 2.6 - 2.6 * order[m])

    rates = np.array([e[4] for e in edges])
    lo, hi = np.log10(rates.min()), np.log10(rates.max())
    width = lambda r: 1.0 + 4.5 * ((np.log10(r) - lo) / (hi - lo) if hi > lo else 1.0)       # noqa: E731
    colors = {"target": "#d62728", "intermediate": "#8fb8de", "reservoir": "#8fd19e", "depth limit": "#f2d27a",
              "other": "#dddddd"}
    follow = _elements(follow)
    palette = {"C": "#8c564b", "S": "#c9a000", "N": "#2ca02c", "O": "#1f77b4", "H": "#7f7f7f"}

    def edge_color(species: str):
        got = [e for e in follow if element_counts(species).get(e, 0)]
        if len(got) == 1:
            return palette.get(got[0], "#555555"), got[0]
        if len(got) > 1:
            return "#7b3fb0", "+".join(got)
        return "0.45", ""

    rows, seen_rows = [], set()
    for e in sorted(edges, key=lambda e: -e[4]):                 # one table row per reaction and product
        key = (e[2], e[1], round(e[4], 12))
        if key not in seen_rows:
            seen_rows.add(key)
            rows.append(e)
    ncol = 1 if len(rows) <= 12 else 2
    per_col = -(-len(rows) // ncol)
    nlay, nmax = len(layers), max(len(m) for m in layers.values())
    h_diag, h_tab = 3.2 + 2.3 * nmax, 0.62 + 0.21 * min(len(rows), per_col)
    fig = plt.figure(figsize=(5 + 3.8 * nlay, h_diag + h_tab))
    gs = fig.add_gridspec(2, 1, height_ratios=[h_diag, h_tab], hspace=0.04)
    ax, tx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    ax.set_axis_off()
    tx.set_axis_off()
    xs, ys = [v[0] for v in pos.values()], [v[1] for v in pos.values()]
    ax.set_xlim(min(xs) - 1.8, max(xs) + 1.8)
    ax.set_ylim(min(ys) - 1.5, max(ys) + 1.5)
    fig.canvas.draw()

    pairs = {(a, b) for a, b, *_ in edges}
    seen: dict = {}
    labels = []
    pct = lambda f: f"{100 * f:.0f}%" if f >= 0.005 else "<1%"                                      # noqa: E731
    for a, b, lab, eq, rate, f_dst, f_src in edges:
        n = seen.get((a, b), 0)
        seen[(a, b)] = n + 1
        rad = 0.22 + 0.25 * n
        if abs(pos[a][0] - pos[b][0]) < 1e-9:
            rad += 0.25
        col = edge_color(a)[0]
        ax.add_patch(FancyArrowPatch(pos[a], pos[b], connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
                                     mutation_scale=18, lw=width(rate), color=col, alpha=0.85,
                                     shrinkA=34, shrinkB=34, zorder=1))
        (x1, y1), (x2, y2) = ax.transData.transform(pos[a]), ax.transData.transform(pos[b])
        mx, my = (x1 + x2) / 2 + 0.5 * rad * (y2 - y1), (y1 + y2) / 2 - 0.5 * rad * (x2 - x1)
        mx, my = ax.transData.inverted().transform((mx, my))
        labels.append(ax.text(mx, my, f"{lab}  {pct(f_dst)} | {pct(f_src)}", fontsize=8.5, ha="center", va="center", zorder=3,
                              bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, lw=1.1)))
    boxes = []
    for sp_, (x, y) in pos.items():
        kind, prod, loss, expanded = nodes[sp_]
        sub = f"\nprod {prod:.1e}" if prod else ""
        boxes.append(ax.text(x, y, sp_ + sub, fontsize=12, fontweight="bold", ha="center", va="center", zorder=4,
                             bbox=dict(boxstyle="round,pad=0.45", fc=colors.get(kind, "#cccccc"), ec="k", lw=1.2)))

    # push overlapping labels apart (and away from the species boxes)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    ext = lambda t: t.get_window_extent(rend)                                                     # noqa: E731
    fixed = [ext(t).expanded(1.03, 1.1) for t in boxes]
    for _ in range(120):
        moved = False
        cur = [ext(t) for t in labels]
        for i in range(len(labels)):
            for j in list(range(i + 1, len(labels))) + [None]:
                other = fixed[0:0] if j is None else [cur[j]]
                for ob in (fixed if j is None else other):
                    ox = min(cur[i].x1, ob.x1) - max(cur[i].x0, ob.x0)
                    oy = min(cur[i].y1, ob.y1) - max(cur[i].y0, ob.y0)
                    if ox > 0 and oy > 0:
                        ci = ((cur[i].x0 + cur[i].x1) / 2, (cur[i].y0 + cur[i].y1) / 2)
                        co = ((ob.x0 + ob.x1) / 2, (ob.y0 + ob.y1) / 2)
                        share = 1.0 if j is None else 0.5
                        if oy <= ox:
                            d = (oy + 2) * (1 if ci[1] >= co[1] else -1)
                            dx, dy = 0.0, d * share
                        else:
                            d = (ox + 2) * (1 if ci[0] >= co[0] else -1)
                            dx, dy = d * share, 0.0
                        for k, sgn in ((i, 1.0), (j, -1.0)) if j is not None else ((i, 1.0),):
                            cx, cy = ((cur[k].x0 + cur[k].x1) / 2, (cur[k].y0 + cur[k].y1) / 2)
                            nx, ny = ax.transData.inverted().transform((cx + sgn * dx, cy + sgn * dy))
                            labels[k].set_position((nx, ny))
                        moved = True
                        cur = [ext(t) for t in labels]
        if not moved:
            break
        fig.canvas.draw()

    # table of the drawn reactions
    for c in range(ncol):
        chunk = rows[c * per_col:(c + 1) * per_col]
        lines = [f"{'reaction':<8} {'':<34} {'rate ' + unit:>14} {'% of product prod.':>19} {'% of precursor loss':>20}"] + [
            f"{e[2]:<8} {e[3]:<34.34} {e[4]:>14.2e} {pct(e[5]):>10} of {e[1]:<6.6} {pct(e[6]):>8} of {e[0]:<6.6}" for e in chunk]
        tx.text(c / ncol, 1.0, "\n".join(lines), family="monospace", fontsize=8.5, va="top", ha="left",
                transform=tx.transAxes)

    handles = [plt.Line2D([], [], marker="s", ls="", ms=11, mfc=c, mec="k", label=k) for k, c in colors.items()
               if any(nodes[m][0] == k for m in dist)]
    leg = ax.legend(handles=handles, loc="lower left", fontsize=10, title="species", frameon=True)
    if follow:
        ax.add_artist(leg)
        used = {}
        for a_, *_ in edges:
            col, tag = edge_color(a_)
            if tag:
                used[tag] = col
        ax.legend(handles=[plt.Line2D([], [], color=c_, lw=4, label=t_) for t_, c_ in used.items()],
                  loc="lower right", fontsize=10, title="arrow carries", frameon=True)
    ax.set_title(title + f"\nEvery species shows its {top} largest sources and {top} largest sinks. Arrows run from precursor "
                 f"to product; width ~ log(net rate) [{unit}]\nlabel = reaction, share of the product's production | "
                 "share of the precursor's loss"
                 f"\n(arrows below {100 * min_share:g}% for both species are left out)", fontsize=11)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def run_pathways(cfg: Config, *, species=None, pressure_pa=None, column=None, follow=None, depth=None,
                 min_fraction=None, top_edges=None, log=print):
    """Trace the pathways of ``pathways.species`` in the saved state of ``cfg`` (``Concentration.dat``).

    With several species each is traced in turn, to its own files, and the result is a list of trees.
    """
    pc = cfg.pathways
    names = species_names(pc.species if species is None else species)
    if not names:
        raise ValueError("pathways.species is empty")
    if len(names) > 1:
        return [run_pathways(cfg, species=n, pressure_pa=pressure_pa, column=column, follow=follow, depth=depth,
                             min_fraction=min_fraction, top_edges=top_edges, log=log) for n in names]
    species = names[0]
    p0 = pc.pressure_pa if pressure_pa is None else float(pressure_pa)
    column = pc.column if column is None else column
    follow = _elements(pc.follow if follow is None else follow)
    depth = pc.depth if depth is None else int(depth)
    min_fraction = pc.min_fraction if min_fraction is None else float(min_fraction)
    top_edges = pc.top_edges if top_edges is None else int(top_edges)

    model = Model(cfg)
    imode = cfg.solver.imode
    cfg.solver.imode = 2                                           # read the saved state
    state = model.initial_state()
    cfg.solver.imode = imode
    J = np.asarray(model.photolysis().rates(model.full_density(state)))

    tracer = Tracer(model, state, J, pressure_pa=p0, column=column)
    std = resolve_species(model, species)
    tree = trace(tracer, std, follow=follow, depth=depth, min_fraction=min_fraction,
                 stop_mixing_ratio=pc.stop_mixing_ratio, ignore=pc.ignore)
    where = "the whole column" if column else f"{p0:g} Pa ({p0 / 100:g} mbar)"
    head = (f"Formation pathways of {tree.species} at {where}; rates in {tracer.unit}\n"
            f"follow element(s): {', '.join(follow) or 'all reactants'}; branches below {100 * min_fraction:g}% of the production "
            f"are not traced\n"
            "production and loss are by reactions; transport, condensation and rain-out are + where they add the species and "
            "- where they remove it\n"
            "each line: branching ratio, rate, [reaction]; ◆ = precursor traced next; the flux a branch passes to "
            f"{tree.species} is its rate times the branching ratios above it\n\n")
    text = head + render(tree, tracer.unit)

    out = cfg.out_dir / "pathways"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"Pathways_{tree.species}{'_column' if column else ''}"
    (out / f"{stem}.txt").write_text(text + "\n", encoding="utf-8")
    with open(out / f"{stem}_paths.dat", "w", encoding="utf-8") as f:
        f.write(f"# flux to {tree.species} [{tracer.unit}], fraction of its production, chain (branching ratio at each step)\n")
        for flux, chain in paths(tree):
            f.write(f"{flux:12.4e} {flux / tree.production:9.4f}  {chain}\n")
    gnodes, gedges = build_graph(tracer, tree, follow=follow, ignore=pc.ignore,
                                 stop_mixing_ratio=pc.stop_mixing_ratio, top=top_edges, min_share=pc.min_share)
    plot_pathways(gnodes, gedges, tree.species, tracer.unit, f"Pathways of {tree.species} at {where}"
                  + (f" (following {', '.join(follow)})" if follow else ""), out / f"{stem}.png", follow, top_edges, pc.min_share, dpi=cfg.plots.dpi)
    log(text)
    log(f"\n[pathways] written to {out}")
    return tree
