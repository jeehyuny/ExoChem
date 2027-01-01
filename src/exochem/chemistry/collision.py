"""Collision-limit test for thermal reactions.

A bimolecular rate coefficient cannot exceed the rate at which the two molecules collide.  Following RMG
(``Reaction.check_collision_limit_violation``, Wang et al. 2017, Combust. Flame 187, 199) the limit is the
Lennard-Jones collision rate

    k_coll = sqrt(8 pi kB T / mu) * sigma^2 * Omega(T*) * N_A,   T* = kB T / eps,

with ``sigma`` the arithmetic mean of the collision diameters, ``eps`` the geometric mean of the well depths
and ``mu`` the reduced mass of the species on that side of the reaction.

Both directions are tested wherever that side has two or more species.  Reactions with one species on a
side (unimolecular directions) and photolysis are not tested.  A reaction is evaluated at the extreme
temperatures and, if its rate depends on pressure (third-body, falloff, PLOG, Chebyshev), at the extreme
pressures as well.  Rates are evaluated as the model uses them, with M = P / kB T.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .mechanism import K_BOLTZMANN, P_STANDARD

KB = 1.380649e-23            # J/K
NA = 6.02214076e23           # 1/mol
AMU_KG = 1.0 / (1000.0 * NA)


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


# result codes
UNCHANGED, TREATED, UNRESOLVED = 0, 1, 3
CASE_NAME = {TREATED: "treated", UNRESOLVED: "unresolved"}


def limit_rate(k, k_lo, k_hi, lim, lim_lo, lim_hi):
    """Bring a rate coefficient under the collision limit with one smooth formula.

    ``k`` and ``lim`` are the rate and the collision limit at the points of interest (arrays over layers);
    ``k_lo`` and ``k_hi`` are the rate at the lowest and the highest temperature of the model, at each
    point's own pressure, and ``lim_lo``, ``lim_hi`` the limit at those temperatures.

    A direction is *treated* when its rate exceeds the limit at the lowest temperature at any point (the
    barrierless / negative-barrier behaviour).  Its rate is then replaced everywhere by::

        k = lim(T) * min(1, k_hi / lim_hi)

    i.e. the highest-temperature rate is kept and the curve is parallel to the collision rate; where even the
    highest-temperature rate is above the limit the ratio is capped at 1 and the rate is the collision rate.
    The result never exceeds the limit, is largest at the highest temperature, and varies smoothly with
    pressure (no switching of rules between layers).

    A direction that is above the limit only at the highest temperature is *unresolved*: it is left as it is.

    Returns ``(k_new, case)`` with ``case`` one of ``UNCHANGED, TREATED, UNRESOLVED`` (one value per direction).
    """
    k, lim = np.asarray(k, float), np.asarray(lim, float)
    k_lo, k_hi = np.asarray(k_lo, float), np.asarray(k_hi, float)
    if np.any(k_lo > lim_lo):
        ratio = np.minimum(1.0, k_hi / lim_hi)
        return lim * ratio, TREATED
    if np.any(k_hi > lim_hi):
        return k, UNRESOLVED
    return k, UNCHANGED


@dataclass
class Correction:
    label: str
    equation: str
    direction: str
    case: int                # TREATED / UNRESOLVED
    layers: int              # number of layers the rule was applied to
    clamped: int             # of these, layers where the rate equals the collision rate
    before: np.ndarray       # rate coefficient per layer before / after the treatment
    after: np.ndarray
    limit: np.ndarray        # collision limit per layer
    t: np.ndarray            # layer temperature [K]
    p: np.ndarray            # layer pressure [Pa]
    max_ratio_after: float   # largest k / limit left over the layers (<= 1 unless unresolved)


def _conditions(rx, tmin, tmax, pmin, pmax):
    c = [(tmin, pmin)]
    if tmax != tmin:
        c.append((tmax, pmin))
    if rx.kind != "elementary" and pmax != pmin:
        c.append((tmin, pmax))
        if tmax != tmin:
            c.append((tmax, pmax))
    return c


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


def correct_reaction(asm, t, kf, kr, tl, pl, threebody, transport, tmin, tmax, m_ratio=None):
    """Apply :func:`limit_rate` to the forward and reverse rate of one thermal reaction.

    ``kf``, ``kr`` are the rate coefficients at the layers (``tl`` [K], ``pl`` [Pa]).  Detailed balance is kept:
    when one direction is corrected the other is recomputed from it with the equilibrium constant.  The
    forward direction is treated first; the reverse is then tested with the corrected forward rate.
    Directions with fewer than two species, or species without transport data, are left alone.
    See :func:`limit_rate` for the rule.
    Returns ``(kf, kr, [Correction, ...])``.
    """
    from .network import reaction_label

    rx = t.rx
    kf, kr = np.array(kf, float), np.array(kr, float)
    has_rev = bool(np.any(kr > 0))
    g = {n: asm.thermo[n].g_rt for n in set(t.reactants) | set(t.products) if n in asm.thermo}

    def f_of(T):                                              # kr / kf
        if not has_rev:
            return np.zeros_like(np.asarray(T, float))
        dg = sum(np.asarray(g[n](T), float) for n in t.products) - sum(np.asarray(g[n](T), float) for n in t.reactants)
        dn = len(t.products) - len(t.reactants)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            out = np.exp(dg - dn * np.log(P_STANDARD / (K_BOLTZMANN * np.asarray(T, float)) * 1e-6))
        return np.nan_to_num(out, nan=0.0, posinf=0.0)

    def corner(T):
        Ta = np.full(tl.shape, float(T))                      # some rate laws need T and P of equal shape
        M = pl / (K_BOLTZMANN * Ta) * 1e-6
        share = rx.default_efficiency if m_ratio is None else m_ratio   # [M] over the total density
        k = np.broadcast_to(np.asarray(rx.forward(Ta, pl, share * M), float), tl.shape).copy()
        return k * (threebody if rx.has_third_body else 1.0)

    f_l, f_h, f_t = f_of(tmin), f_of(tmax), f_of(tl)
    kfl, kfh = corner(tmin), corner(tmax)
    kf0, kr0 = kf.copy(), kr.copy()
    events = []                                               # (direction, case, mask of layers)

    def run(direction, species, k, kl, kh):
        sp = [transport[asm.names[n]] for n in species]
        lim, ll, lh = collision_limit(sp, tl), collision_limit(sp, tmin), collision_limit(sp, tmax)
        new, case = limit_rate(k, kl, kh, lim, ll, lh)
        newl, _ = limit_rate(kl, kl, kh, ll, ll, lh)
        newh, _ = limit_rate(kh, kl, kh, lh, ll, lh)
        return new, case, newl, newh, lim

    limits, events = {}, []                                   # events: (direction, case)
    if len(t.reactants) >= 2 and all(asm.names.get(n) in transport for n in t.reactants):
        sp = [transport[asm.names[n]] for n in t.reactants]
        lim, ll, lh = collision_limit(sp, tl), collision_limit(sp, tmin), collision_limit(sp, tmax)
        new, case = limit_rate(kf, kfl, kfh, lim, ll, lh)
        limits["forward"] = lim
        if case == TREATED:
            r = np.minimum(1.0, kfh / lh)
            kfl, kfh = ll * r, lh * r                          # corner rates after the treatment
            kf = new
            kr = kf * f_t if has_rev else kr
        if case != UNCHANGED:
            events.append(("forward", case))
    if has_rev and len(t.products) >= 2 and all(asm.names.get(n) in transport for n in t.products):
        sp = [transport[asm.names[n]] for n in t.products]
        lim, ll, lh = collision_limit(sp, tl), collision_limit(sp, tmin), collision_limit(sp, tmax)
        new, case = limit_rate(kf * f_t, kfl * f_l, kfh * f_h, lim, ll, lh)
        limits["reverse"] = lim
        if case == TREATED:
            ok = (f_t > 0) & np.isfinite(f_t)
            kf = np.where(ok, new / np.where(ok, f_t, 1.0), kf)
            kr = kf * f_t
        if case != UNCHANGED:
            events.append(("reverse", case))

    label = reaction_label(t.kind, t.index)
    logs = []
    for direction, case in events:
        before, after = (kf0, kf) if direction == "forward" else (kr0, kr)
        lim = limits[direction]
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = after / lim
            worst = float(np.nanmax(ratio))
        treated = case == TREATED
        logs.append(Correction(label, rx.equation, direction, case, tl.size if treated else 0,
                               int((ratio > 1 - 1e-9).sum()) if treated else 0, before, after, lim,
                               np.asarray(tl, float), np.asarray(pl, float), worst))
    return kf, kr, logs


def check_collision_limits(asm, transport: dict, tmin: float, tmax: float, pmin: float, pmax: float):
    """Test every thermal reaction of an assembly.  Returns ``(violations, summary)``.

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
        for T, P in _conditions(rx, tmin, tmax, pmin, pmax):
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
