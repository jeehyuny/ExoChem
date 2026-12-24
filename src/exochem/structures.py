"""Drawings of the molecular structure of every species in the model, written as one PDF.

The structure of a species is its molecular graph (the adjacency list that identifies it).  The
drawing is made with matplotlib only, so nothing beyond the packages the model already needs is
required.  Conventions:

* heavy atoms (everything but hydrogen) are the vertices; their hydrogens are written in the label
  (``CH3``, ``NH2``, ``SH``), as in a condensed structural formula;
* bonds are one, two or three parallel lines (single, double, triple); an aromatic bond is a
  line with a dashed one beside it;
* a dot beside an atom is an unpaired electron (a radical); a ``+`` or ``-`` is a formal charge;
* hydrogen-only species (H, H2) are drawn explicitly; a species with a single heavy atom (H2O, NH3,
  CH4, S) is the label alone.

The layout is computed from the graph (stress majorisation of the graph distances), so rings come
out as regular polygons and chains as zig-zags without any drawing library.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_ORDER = {"S": 1, "D": 2, "T": 3, "Q": 4, "B": 1.5}
_FONT = "DejaVu Sans"
# label colours by element (the usual CPK-like scheme used by chemistry drawing programs)
_COLOR = {"O": "#d62020", "N": "#2030d6", "S": "#a88a00", "Cl": "#1a9a1a", "F": "#1a9a1a", "P": "#d97a00"}


# ---------------------------------------------------------------------------------------------
# layout
# ---------------------------------------------------------------------------------------------
def _distances(adj_list: list, n: int) -> np.ndarray:
    d = np.full((n, n), np.inf)
    for s in range(n):
        d[s, s] = 0.0
        queue = [s]
        for u in queue:
            for v in adj_list[u]:
                if d[s, v] == np.inf:
                    d[s, v] = d[s, u] + 1.0
                    queue.append(v)
    d[np.isinf(d)] = n                                   # separate fragments (should not occur)
    return d


def _tree_layout(adj_list: list, straight: list) -> np.ndarray:
    """Layout of an acyclic graph with the usual drawing conventions: 120 degree bond angles, chains in a
    zig-zag, and atoms flagged ``straight`` (triple bond or two double bonds: sp) with a 180 degree angle."""
    n = len(adj_list)
    root = max(range(n), key=lambda i: (len(adj_list[i]), -i))
    xy = np.zeros((n, 2))
    seen = {root}
    flip = {root: 1}

    def place(u: int, heading: float | None, parent: int | None) -> None:
        kids = [v for v in sorted(adj_list[u]) if v != parent]
        if not kids:
            return
        k = len(kids)
        if heading is None:                                  # root: spread evenly (a straight pair when sp)
            if k == 2 and straight[u]:
                angs = [0.0, np.pi]
            elif k == 2:
                angs = [np.pi / 2 - np.pi / 3, np.pi / 2 + np.pi / 3]
            else:
                angs = [np.pi / 2 + 2 * np.pi * i / k for i in range(k)]
        elif straight[u] and k == 1:
            angs = [heading]
        elif k == 1:                                         # zig-zag: turn alternately left and right
            angs = [heading + flip[u] * np.pi / 3]
        elif k == 2:
            angs = [heading - np.pi / 3, heading + np.pi / 3]
        elif k == 3:
            angs = [heading - np.pi / 2, heading, heading + np.pi / 2]
        else:
            angs = list(heading + np.linspace(-0.75 * np.pi, 0.75 * np.pi, k))
        for v, a in zip(kids, angs):
            xy[v] = xy[u] + [np.cos(a), np.sin(a)]
            seen.add(v)
            flip[v] = -flip[u] if k == 1 and heading is not None and not straight[u] else flip[u]
            place(v, a, u)

    place(root, None, None)
    return xy - xy.mean(0)


def layout(adj_list: list, straight: list | None = None) -> np.ndarray:
    """2-D coordinates (bond length 1) of a small graph.  An acyclic graph gets the textbook layout (120 degree
    angles, zig-zag chains, straight sp atoms); a graph with rings is placed by stress majorisation of the graph
    distances, which turns rings into regular polygons."""
    n = len(adj_list)
    if n == 1:
        return np.zeros((1, 2))
    if n == 2:
        return np.array([[-0.5, 0.0], [0.5, 0.0]])
    if sum(len(a) for a in adj_list) // 2 == n - 1:                       # a tree
        xy = _tree_layout(adj_list, straight or [False] * n)
        u, sv, vt = np.linalg.svd(xy, full_matrices=False)               # long axis horizontal
        xy = xy @ vt.T
        if xy[np.argmax(np.abs(xy[:, 0])), 0] < 0:
            xy[:, 0] *= -1
        if xy[np.argmax(np.abs(xy[:, 1])), 1] < 0:
            xy[:, 1] *= -1
        return xy
    d = _distances(adj_list, n)
    w = 1.0 / np.where(d > 0, d, 1.0) ** 2
    np.fill_diagonal(w, 0.0)
    best, best_stress = None, np.inf
    rng = np.random.default_rng(7)                      # fixed seed: the same molecule is always drawn the same way
    for trial in range(6):
        ang = np.arange(n) * 2.0 * np.pi / n + (0.0 if trial == 0 else rng.uniform(0, 0.5))
        x = np.c_[np.cos(ang), np.sin(ang)] * (0.5 + 0.5 * n / 3.0)
        if trial:
            x = x + rng.normal(0.0, 0.3, x.shape)
        vsum = np.diag(w.sum(1)) - w
        pinv = np.linalg.pinv(vsum)
        for _ in range(300):
            delta = x[:, None, :] - x[None, :, :]
            dist = np.linalg.norm(delta, axis=2)
            np.fill_diagonal(dist, 1.0)
            b = -w * d / dist
            np.fill_diagonal(b, 0.0)
            np.fill_diagonal(b, -b.sum(1))
            x = pinv @ b @ x
        dist = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=2)
        stress = float((w * (dist - d) ** 2).sum())
        if stress < best_stress - 1e-9:
            best, best_stress = x.copy(), stress
    x = best - best.mean(0)
    # long axis horizontal; the same molecule always gets the same orientation
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    x = x @ vt.T
    if x[:, 0].mean() != 0 and x[np.argmax(np.abs(x[:, 0])), 0] < 0:
        x[:, 0] *= -1
    if n > 2 and x[np.argmax(np.abs(x[:, 1])), 1] < 0:
        x[:, 1] *= -1
    bond = [np.linalg.norm(x[i] - x[j]) for i in range(n) for j in adj_list[i] if j > i]
    return x / np.mean(bond)


# ---------------------------------------------------------------------------------------------
# one molecule
# ---------------------------------------------------------------------------------------------
def _label(adj, i: int, n_h: int, left: bool = False) -> str:
    """Atom label with its hydrogens: ``CH3``; written ``H3C`` for an atom whose bond points to the left."""
    a = adj.atoms[i]
    text = a.element
    if n_h == 1:
        text = "H" + text if left else text + "H"
    elif n_h > 1:
        text = f"H$_{{{n_h}}}$" + text if left else text + f"H$_{{{n_h}}}$"
    if a.c:
        text += "$^{" + ("+" if a.c > 0 else "-") + ("" if abs(a.c) == 1 else str(abs(a.c))) + "}$"
    return text


def draw_molecule(ax, adj, title: str = "", subtitle: str = "", scale: float = 1.0) -> None:
    """Draw one species into ``ax``; ``scale`` shrinks fonts and lines for small cells."""
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():                      # a thin box around each species
        sp.set_edgecolor("0.65")
        sp.set_linewidth(0.7)
    heavy = [i for i, a in enumerate(adj.atoms) if a.element != "H"]
    if not heavy:                                        # H, H2: drawn explicitly
        heavy = list(range(len(adj.atoms)))
    pos_of = {g: k for k, g in enumerate(heavy)}
    nbrs = [[pos_of[j] for j in adj.bonds[g] if j in pos_of] for g in heavy]
    n_h = {g: sum(1 for j in adj.bonds[g] if adj.atoms[j].element == "H" and j not in pos_of) for g in heavy}
    straight = []
    for g in heavy:
        orders = [adj.bonds[g][j] for j in adj.bonds[g] if j in pos_of]
        straight.append(len(orders) == 2 and ("T" in orders or orders.count("D") == 2))
    xy = layout(nbrs, straight)

    # bonds
    for k, g in enumerate(heavy):
        for j in adj.bonds[g]:
            if j not in pos_of or pos_of[j] <= k:
                continue
            m = pos_of[j]
            order = adj.bonds[g][j]
            p, q = xy[k], xy[m]
            v = q - p
            length = np.linalg.norm(v)
            e = v / length
            perp = np.array([-e[1], e[0]])
            shrink = 0.0
            lo, hi = p + e * 0.30, q - e * 0.30          # leave room for the atom labels
            lines = {"S": [0.0], "D": [-0.07, 0.07], "T": [-0.12, 0.0, 0.12], "Q": [-0.15, -0.05, 0.05, 0.15],
                     "B": [0.0, 0.1]}.get(order, [0.0])
            for t, off in enumerate(lines):
                ax.plot([lo[0] + perp[0] * off, hi[0] + perp[0] * off],
                        [lo[1] + perp[1] * off, hi[1] + perp[1] * off],
                        color="0.15", lw=1.4 * scale, solid_capstyle="round",
                        ls="--" if (order == "B" and t == 1) else "-")

    # atoms: labels, radical dots
    for k, g in enumerate(heavy):
        x, y = xy[k]
        left = len(nbrs[k]) == 1 and n_h[g] > 0 and xy[nbrs[k][0]][0] > x + 0.2
        ax.text(x, y, _label(adj, g, n_h[g], left), ha="center", va="center", fontsize=11 * scale, fontfamily=_FONT,
                color=_COLOR.get(adj.atoms[g].element, "0.05"), zorder=3, bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none"))
        u = adj.atoms[g].u
        if u:
            away = np.zeros(2)
            for m in nbrs[k]:
                d = xy[m] - xy[k]
                away -= d / np.linalg.norm(d)
            if np.linalg.norm(away) < 1e-6:
                away = np.array([0.0, 1.0])
            away /= np.linalg.norm(away)
            perp = np.array([-away[1], away[0]])
            for t in range(u):
                off = (t - (u - 1) / 2.0) * 0.17
                c = xy[k] + away * 0.42 + perp * off
                ax.plot([c[0]], [c[1]], "o", ms=3.8 * scale, color="crimson", zorder=4)

    lim = max(1.6, float(np.abs(xy).max()) + 0.8)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim * 0.95, lim * 0.95)
    if title:
        ax.text(0.5, 0.96, title, transform=ax.transAxes, ha="center", va="top", fontsize=11 * scale,
                fontweight="bold", fontfamily=_FONT)
    if subtitle:
        ax.text(0.5, 0.03, subtitle, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5 * scale,
                color="0.35", fontfamily=_FONT)


# ---------------------------------------------------------------------------------------------
# the PDF
# ---------------------------------------------------------------------------------------------
def species_entries(model) -> list:
    """``[(name, Adjacency), ...]`` of the species of a model, in the order of the species list."""
    sp = model.species
    graphs = model.assembly.graphs
    return [(str(n), graphs[int(s)]) for n, s in zip(sp.name, sp.std) if int(s) in graphs]


def write_structures_pdf(entries, path, title: str = "", columns: int = 9, rows: int = 14) -> Path:
    """Write ``entries`` = [(name, Adjacency), ...] as a PDF, ``columns`` x ``rows`` per A4 page (126 species by default,
    so a typical model fits on one page)."""
    import matplotlib
    from matplotlib.backends.backend_pdf import PdfPages
    import matplotlib.pyplot as plt

    import logging

    class _NoAspectNotice(logging.Filter):
        """Cells of the grid are not the same shape as the drawing area, so matplotlib adjusts the y range and
        logs 'Ignoring fixed y limits ...' for each such cell. The adjustment is what we want; drop the notice."""
        def filter(self, record):
            return "Ignoring fixed" not in record.getMessage()

    mpl_log, notice = logging.getLogger("matplotlib.axes._base"), _NoAspectNotice()
    mpl_log.addFilter(notice)
    try:
        return _write_pdf(entries, path, title, columns, rows, matplotlib, PdfPages, plt)
    finally:
        mpl_log.removeFilter(notice)


def _write_pdf(entries, path, title, columns, rows, matplotlib, PdfPages, plt) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    per_page = columns * rows
    scale = min(1.0, 5.0 / columns * 1.1)
    npage = max(1, -(-len(entries) // per_page))
    with matplotlib.rc_context({"pdf.fonttype": 42}), PdfPages(path) as pdf:
        for page in range(npage):
            fig, axes = plt.subplots(rows, columns, figsize=(8.27, 11.69))          # A4 portrait
            fig.suptitle((title + "  " if title else "") + f"molecular structures ({page + 1}/{npage})",
                         fontsize=10, y=0.992, fontfamily=_FONT)
            flat = np.atleast_1d(axes).ravel()
            for ax in flat:
                ax.axis("off")                                  # unused cells stay empty
            chunk = entries[page * per_page:(page + 1) * per_page]
            for ax, (name, adj) in zip(flat, chunk):
                ax.axis("on")
                draw_molecule(ax, adj, title=name, subtitle=f"{adj.formula}, m={adj.multiplicity}", scale=scale)
            fig.subplots_adjust(left=0.01, right=0.99, top=0.965, bottom=0.01, hspace=0.06, wspace=0.06)
            pdf.savefig(fig)
            plt.close(fig)
    return path


def write_model_structures(model, path) -> Path:
    """Structures of all species of ``model`` into ``path`` (a PDF)."""
    return write_structures_pdf(species_entries(model), path, title=model.cfg.name)
