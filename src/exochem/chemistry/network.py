"""Unified reaction network.

Every thermal reaction, whichever file it comes from (RMG YAML or manual YAML), is the same object::

    sum_i nu_i^r A_i  <->  sum_j nu_j^p B_j      kf(layer), kr(layer)

(up to three reactants and three products).  Photolysis reactions are kept
separate because their rate ``J`` changes during the run.  Everything that
follows (rates, source terms, Jacobian) is generic code over these arrays.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

import numpy as np


_KIND_NAME = {"G": "rmg", "U": "manual", "P": "photolysis"}      # internal kind -> label prefix
_NAME_KIND = {v: k for k, v in _KIND_NAME.items()}


def reaction_label(kind: str, n) -> str:
    """Reaction label: ``rmg-490`` (RMG YAML), ``manual-18`` (manual YAML), ``photolysis-7``.

    The number is the reaction's 1-based position in its source file.
    """
    return f"{_KIND_NAME[kind]}-{int(n)}"


def parse_reaction_label(label: str):
    """Inverse of :func:`reaction_label`: ``"rmg-490"`` -> ``("G", 490)``."""
    m = re.fullmatch(r"([A-Za-z]+)[-_ ]?(\d+)", str(label).strip())
    if m and m.group(1).lower() in _NAME_KIND:
        return _NAME_KIND[m.group(1).lower()], int(m.group(2))
    raise ValueError(f"bad reaction label '{label}' (expected e.g. rmg-490, manual-18 or photolysis-7)")


# Species that never take part in reversed reactions: excited states and species whose thermodynamics
# is not meaningful for detailed balance.  Matched by name.
IRREVERSIBLE_NAMES = frozenset({"O(1D)", "SO21", "SO23", "HNO4", "CMHA"})


def irreversible_columns(asm) -> frozenset:
    """Species numbers (density-table columns + 1) of the species in :data:`IRREVERSIBLE_NAMES`."""
    return frozenset(n for n, name in asm.names.items() if name in IRREVERSIBLE_NAMES)


@dataclass
class Network:
    nsp: int
    kind: list              # "G" (RMG YAML) or "U" (manual YAML) per thermal reaction
    std: np.ndarray         # position of the reaction in its source file
    react: np.ndarray       # (n, 3) species column index, ``nsp`` = padding
    prod: np.ndarray        # (n, 3)
    kf: np.ndarray          # (nlayer, n)
    kr: np.ndarray          # (nlayer, n)
    # photolysis
    p_std: np.ndarray       # (nP,) photolysis reaction number (row of the photolysis table)
    p_react: np.ndarray     # (nP,) species column
    p_prod: np.ndarray      # (nP, 3)
    p_lib: np.ndarray       # (nP, 8) photolysis table rows: reactant, products, wavelength window, channel
    collision_log: list = field(default_factory=list)   # Correction records (collision-limit treatment)
    # third bodies whose efficiencies depend on the composition
    third_bodies: list = field(default_factory=list)    # (column of kf, ThermalReaction)
    layer_rates: object = None                          # (ThermalReaction, M / total density) -> (kf, kr, corrections)
    total_density: np.ndarray = None                    # (nlayer,) [cm-3]
    scale: np.ndarray = None                            # (n,) factor on each rate, used by the sensitivity analysis
    _warned: set = field(default_factory=set)

    def update_third_bodies(self, x) -> None:
        """Rates of the reactions with listed efficiencies or a named collider, for the densities ``x`` (nlayer, nsp).

        The third-body density is ``[M] = sum_i e_i n_i``: ``e_i`` is the listed efficiency of species i and otherwise
        the default one, 1 for ``+ M`` and 0 for a named collider such as ``(+N2)``.
        """
        x = np.asarray(x, float)
        for col, t in self.third_bodies:
            default = t.rx.default_efficiency
            M = default * self.total_density
            for number, e in t.efficiencies.items():
                M = M + (e - default) * x[:, number - 1]
            ratio = np.maximum(M, 0.0) / self.total_density
            if default == 0.0 and t.efficiencies and ratio.max() < 1e-3 and col not in self._warned:
                self._warned.add(col)
                warnings.warn(f"reaction '{t.rx.equation}': its collision partner is a trace gas here (mixing ratio "
                              f"below 1e-3), so the reaction is very slow; check that the rate suits this atmosphere")
            kf, kr, _ = self.layer_rates(t, ratio)
            self.kf[:, col] = kf * self.scale[col]
            self.kr[:, col] = kr * self.scale[col]

    @property
    def n_thermal(self) -> int:
        return self.react.shape[0]

    @property
    def n_photo(self) -> int:
        return self.p_react.shape[0]


def _pad(species, nsp, width=3):
    sp = [s for s in species if s > 0][:width]
    return [s - 1 for s in sp] + [nsp] * (width - len(sp))


def build_network_assembled(asm, tl: np.ndarray, pl: np.ndarray, MM: np.ndarray, nsp: int,
                            threebody: float = 1.0, collision=None) -> Network:
    """Network from an :class:`~exochem.chemistry.assemble.Assembly` (RMG YAML + manual YAML + photolysis).

    Forward rates come from each reaction's own rate law, with the total density as the third-body
    concentration until :meth:`Network.update_third_bodies` applies the collision efficiencies.  Reverse rates follow from detailed balance with
    the thermo of the species (``Kc = exp(-dG/RT) (P0/kT)^dn``); reactions that involve one of the
    :data:`IRREVERSIBLE_NAMES` species, or are written ``=>``, have none.  ``threebody`` scales every reaction that needs a third body.
    ``collision`` = ``(transport, tmin, tmax)`` switches on the collision-limit treatment of
    :func:`~exochem.chemistry.collision.correct_reaction`; the corrections are kept in ``Network.collision_log``.
    """
    from .mechanism import K_BOLTZMANN, P_STANDARD

    nl = tl.size
    irrev = irreversible_columns(asm)
    g = {n: np.asarray(t.g_rt(tl), float) for n, t in asm.thermo.items()}
    c0 = P_STANDARD / (K_BOLTZMANN * tl) * 1e-6                     # standard-state density [cm-3]

    def layer_rates(t, ratio):
        """``(kf, kr, corrections)`` of one reaction at every layer, with ``[M] = ratio * total density``."""
        rx = t.rx
        k = np.broadcast_to(np.asarray(rx.forward(tl, pl, ratio * MM), float), (nl,)).copy()
        logs = []
        if rx.has_third_body:
            k = k * threebody
        kr = np.zeros(nl)
        reversible = rx.reversible and not (set(t.reactants) | set(t.products)) & irrev
        if reversible and all(n in g for n in t.reactants + t.products):
            dg = sum(g[n] for n in t.products) - sum(g[n] for n in t.reactants)
            dn = len(t.products) - len(t.reactants)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                kr = k * np.exp(dg - dn * np.log(c0))
            kr = np.nan_to_num(kr, nan=0.0, posinf=0.0)
        if collision is not None:
            from .collision import correct_reaction
            k, kr, logs = correct_reaction(asm, t, k, kr, tl, pl, threebody, *collision, m_ratio=ratio)
        return k, kr, logs

    kind, std, react, prod, kf_l, kr_l, log, third_bodies = [], [], [], [], [], [], [], []
    for t in asm.reactions:
        k, kr, logs = layer_rates(t, t.rx.default_efficiency)
        log.extend(logs)
        if t.rx.has_third_body and t.efficiencies:
            third_bodies.append((len(kind), t))
        kind.append(t.kind)
        std.append(t.index)
        react.append(_pad(list(t.reactants), nsp))
        prod.append(_pad(list(t.products), nsp))
        kf_l.append(k)
        kr_l.append(kr)

    table = asm.photolysis_table()
    p_std = np.array([p.number for p in asm.photolysis], dtype=int)
    P = table[p_std - 1] if p_std.size else np.zeros((0, 8), int)
    return Network(
        nsp=nsp, kind=kind, std=np.array(std, dtype=int), react=np.array(react), prod=np.array(prod),
        kf=np.stack(kf_l, axis=1), kr=np.stack(kr_l, axis=1), p_std=p_std, p_react=P[:, 0] - 1,
        p_prod=np.array([_pad(list(r[1:4]), nsp) for r in P]).reshape(-1, 3), p_lib=P, collision_log=log,
        third_bodies=third_bodies, layer_rates=layer_rates, total_density=np.asarray(MM, float),
        scale=np.ones(len(kind)),
    )

