"""Collision-limit test for thermal reactions.

A bimolecular rate coefficient cannot exceed the rate at which the two molecules collide.  Following RMG
(``Reaction.check_collision_limit_violation``, Wang et al. 2017, Combust. Flame 187, 199) the limit is the
Lennard-Jones collision rate

    k_coll = sqrt(8 pi kB T / mu) * sigma^2 * Omega(T*) * N_A,   T* = kB T / eps,

with ``sigma`` the arithmetic mean of the collision diameters, ``eps`` the geometric mean of the well depths
and ``mu`` the reduced mass of the species on that side of the reaction.

Both directions are tested wherever that side has two or more species.  Reactions with one species on a
side (unimolecular directions) and photolysis are not tested.  Each layer of the atmosphere is tested at its
own temperature and pressure, and a rate that never exceeds the limit is left as written.  A rate that does is
treated according to its kind (see :func:`correct_reaction`).  Rates are evaluated as the model uses them, with
M = P / kB T.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .mechanism import K_BOLTZMANN, P_STANDARD

KB = 1.380649e-23            # J/K
NA = 6.02214076e23           # 1/mol
AMU_KG = 1.0 / (1000.0 * NA)
T_FREEZE = 1000.0            # K; see correct_reaction


@dataclass(frozen=True)
class Transport:
    sigma: float             # collision diameter [m]
    epsilon: float           # Lennard-Jones well depth [J/mol]
    mass: float              # molar mass [kg/mol]


@dataclass
class Violation:
    label: str               # e.g. rmg-490
    equation: str
    direction: str           # forward | reverse
    ratio: float             # k / k_collision
    t: float                 # [K]
    p: float                 # [Pa]


def read_transport(path) -> dict:
    """``name  sigma[A]  epsilon[K]  mass[amu]`` per line (``#`` starts a comment) -> {name: Transport}."""
    out = {}
    with open(path) as f:
        for raw in f:
            line = raw.split("#")[0].split()
            if not line:
                continue
            if len(line) != 4:
                raise ValueError(f"{path}: cannot read line '{raw.strip()}' (expected name sigma epsilon mass)")
            name, sigma, eps, mass = line[0], *map(float, line[1:])
            out[name] = Transport(sigma * 1e-10, eps * KB * NA, mass * 1e-3)
    return out


 
def bare_name(label: str) -> str:
    """``H2O(6)`` -> ``H2O``;  ``CH2(S)(21)`` -> ``CH2(S)``."""
    import re
    return re.sub(r"\(\d+\)$", "", label.strip())


def read_chemkin_transport(path) -> dict:
    """Chemkin ``tran.dat`` -> {bare name: (sigma [A], epsilon/kB [K], label)}.

    Columns: name, shape, epsilon/kB [K], sigma [A], dipole, polarizability, Zrot, ``!`` comment.  RMG's
    numbers in the labels differ between runs, so entries are keyed by the name without ``(n)``; when two
    entries share a bare name the first one is kept.
    """
    out = {}
    with open(path) as f:
        for raw in f:
            if raw.lstrip().startswith("!") or not raw.strip():
                continue
            t = raw.split("!")[0].split()
            if len(t) < 4:
                continue
            out.setdefault(bare_name(t[0]), (float(t[3]), float(t[2]), t[0]))
    return out


def build_transport(asm, rmg=None, manual=None, estimate=None):
    """Transport data for every species of an assembly -> ({species-list name: Transport}, {name: source}).

    Priority: RMG ``tran.dat``, then the manual one, then ``estimate`` (RMG's group-additivity estimate,
    ``transport.txt``).  Masses come from the molecular graph.
    """
    out, source = {}, {}
    tables = [("rmg tran.dat", rmg or {}), ("manual tran.dat", manual or {})]
    for num, name in asm.names.items():
        mass = asm.graphs[num].mass_amu() * 1e-3
        keys = [name, bare_name(asm.thermo_label.get(num, name))]
        for src, tab in tables:
            hit = next((tab[k] for k in keys if k in tab), None)
            if hit and hit[0] > 0 and hit[1] > 0:
                out[name], source[name] = Transport(hit[0] * 1e-10, hit[1] * KB * NA, mass), src
                break
        else:
            if estimate and name in estimate and estimate[name].sigma > 0:
                out[name], source[name] = estimate[name], "RMG estimate"
    return out, source


def collision_limit(species: list, T: float) -> float:
    """Collision rate coefficient [cm3/molecule/s] of the given list of :class:`Transport` (T may be an array)."""
    mass = [s.mass for s in species]
    mu = float(np.prod(mass) / sum(mass))
    sigma = sum(s.sigma for s in species) / len(species)
    eps = float(np.prod([s.epsilon for s in species]) ** (1.0 / len(species)))
    T = np.asarray(T, dtype=float)
    tr = T * KB * NA / eps
    omega = 1.16145 * tr ** -0.14874 + 0.52487 * np.exp(-0.7732 * tr) + 2.16178 * np.exp(-2.437887 * tr)
    k = np.sqrt(8 * math.pi * KB * T * NA / mu) * sigma ** 2 * omega * NA       # m3/mol/s
    k = k * 1e6 / NA
    return float(k) if k.ndim == 0 else k


@dataclass
class Correction:
    label: str
    equation: str
    direction: str           # the direction that exceeded the limit
    layers: int              # number of layers that were changed
    pdep: bool               # pressure-dependent: frozen below T_FREEZE as well as capped
    before: np.ndarray       # rate coefficient per layer before / after the treatment
    after: np.ndarray
    limit: np.ndarray        # collision limit per layer
    t: np.ndarray            # layer temperature [K]
    p: np.ndarray            # layer pressure [Pa]


def rate_of(asm, t, direction: str, T: float, P: float):
    """Rate coefficient [cm3/molecule/s] of one direction of a thermal reaction at T [K], P [Pa], as the model
    uses it (M = P/kT; reverse from detailed balance).  ``None`` if that direction has no rate."""
    from .network import irreversible_columns

    rx = t.rx
    M = P / (K_BOLTZMANN * T) * 1e-6
    kf = float(np.asarray(rx.forward(T, P, (rx.default_efficiency or 1.0) * M)))   # named collider: as if pure
    if direction == "forward":
        return kf
    g = {n: th.g_rt for n, th in asm.thermo.items()}
    reversible = rx.reversible and not (set(t.reactants) | set(t.products)) & irreversible_columns(asm)
    if not (reversible and all(n in g for n in t.reactants + t.products)):
        return None
    dg = sum(float(g[n](T)) for n in t.products) - sum(float(g[n](T)) for n in t.reactants)
    dn = len(t.products) - len(t.reactants)
    return kf * math.exp(dg - dn * math.log(P_STANDARD / (K_BOLTZMANN * T) * 1e-6))


def correct_reaction(asm, t, kf, kr, tl, pl, transport, threebody=1.0, m_ratio=None):
    """Bring the forward and reverse rate of one thermal reaction under the collision limit.

    ``kf``, ``kr`` are the rate coefficients at the layers (``tl`` [K], ``pl`` [Pa]).  Nothing happens to a
    direction that stays below the limit in every layer.  Where one exceeds it:

    * a rate that does not depend on pressure is set to the limit in those layers only;
    * a pressure-dependent rate (third body, falloff, ...) is frozen when cold: in every layer it becomes
      ``min(k, k(T_FREEZE, p) if T < T_FREEZE, k_coll(T))``.  At ``T_FREEZE`` and hotter it is the rate as
      written; colder, it does not grow beyond its value at ``T_FREEZE`` and the local pressure, so it still
      falls with pressure.  A rate is never raised.

    Both directions are always scaled by the same factor, so detailed balance is kept.  Directions with fewer
    than two species, or species without transport data, are not tested.
    Returns ``(kf, kr, [Correction, ...])``.
    """
    from .network import reaction_label

    rx = t.rx
    kf, kr = np.array(kf, float), np.array(kr, float)
    kf0, kr0 = kf.copy(), kr.copy()
    pdep = rx.kind != "elementary"
    events = []                                               # (direction, limit, number of layers)

    def frozen(direction):
        """Rate of one direction as written, at max(T, T_FREEZE) and each layer's pressure."""
        T = np.maximum(tl, T_FREEZE)
        share = rx.default_efficiency if m_ratio is None else m_ratio     # [M] over the total density
        M = share * pl / (K_BOLTZMANN * T) * 1e-6
        k = np.broadcast_to(np.asarray(rx.forward(T, pl, M), float), tl.shape)
        if rx.has_third_body:
            k = k * threebody
        if direction == "reverse":
            g = {n: np.asarray(asm.thermo[n].g_rt(T), float) for n in set(t.reactants) | set(t.products)}
            dg = sum(g[n] for n in t.products) - sum(g[n] for n in t.reactants)
            k = k * np.exp(dg - (len(t.products) - len(t.reactants)) * np.log(P_STANDARD / (K_BOLTZMANN * T) * 1e-6))
        return k

    for direction, species in (("forward", t.reactants), ("reverse", t.products)):
        if len(species) < 2 or any(asm.names.get(n) not in transport for n in species):
            continue
        sp = [transport[asm.names[n]] for n in species]
        lim = collision_limit(sp, tl)
        k = kf if direction == "forward" else kr
        over = k > lim
        if not over.any():
            continue
        new = np.minimum(k, lim)
        if pdep and not events:                           # a second direction is only capped
            new = np.fmin(new, frozen(direction))
        scale = np.where(k > 0, new / np.where(k > 0, k, 1.0), 1.0)
        kf, kr = kf * scale, kr * scale
        events.append((direction, lim, int((new < k).sum())))

    label = reaction_label(t.kind, t.index)
    logs = [Correction(label, rx.equation, d, n, pdep, kf0 if d == "forward" else kr0,
                       kf if d == "forward" else kr, lim, np.asarray(tl, float), np.asarray(pl, float))
            for d, lim, n in events]
    return kf, kr, logs


def check_collision_limits(asm, transport: dict, points):
    """Test every thermal reaction of an assembly at the (T [K], P [Pa]) ``points``, normally those of the
    atmosphere's layers.  Returns ``(violations, summary)``.

    ``summary`` counts the reactions tested, those that pass and fail, and the species without transport data.
    """
    from .network import reaction_label

    tested, failed, no_data = 0, set(), set()
    out: list[Violation] = []
    for t in asm.reactions:
        rx, label = t.rx, reaction_label(t.kind, t.index)
        sides = {"forward": t.reactants, "reverse": t.products}
        sides = {d: s for d, s in sides.items() if len(s) >= 2}
        if not sides:
            continue
        miss = {asm.names.get(n, str(n)) for s in sides.values() for n in s if asm.names.get(n) not in transport}
        if miss:
            no_data |= miss
            continue
        tested += 1
        for T, P in points:
            for direction in sides:
                k = rate_of(asm, t, direction, T, P)
                if k is None:
                    continue
                lim = collision_limit([transport[asm.names[n]] for n in sides[direction]], T)
                if k > lim:
                    failed.add(label)
                    out.append(Violation(label, rx.equation, direction, k / lim, T, P))
    summary = dict(tested=tested, failed=len(failed), passed=tested - len(failed), no_transport=sorted(no_data))
    return out, summary
