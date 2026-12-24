"""Reader for RMG / Cantera-format mechanism files (``chem.yaml``).

RMG writes its mechanisms as Cantera YAML: species with NASA7 (or NASA9) thermodynamics and
reactions in the standard Cantera rate forms.  This module turns such a file into
plain Python objects and evaluates

* forward rate coefficients ``k(T, P, M)``, vectorised over atmospheric layers,
* reverse rate coefficients from the NASA thermodynamics (``kr = kf / Kc``).

Supported reaction types: elementary Arrhenius, ``three-body``, ``falloff``
(Lindemann and Troe), ``pressure-dependent-Arrhenius`` (PLOG) and ``Chebyshev``.
Anything else (surface/sticking reactions, SRI, chemically-activated, Blowers-Masel,
Shomate thermodynamics, reaction orders) raises ``NotImplementedError``
instead of being ignored.

Units.  The file's ``units`` block is honoured (Cantera's defaults when absent:
m, s, kmol, J/kmol).  Internally everything is converted to
**cm3 molecule-1 s-1** (``(cm3/molecule)^(n-1)/s`` for order ``n``), activation
energies to J/mol and pressures to Pa, so the rates plug straight into the
number-density (cm-3) chemistry of the model.

The effective rate coefficient returned for three-body and falloff reactions
already contains the third-body concentration, as in the rest of the code:
``rate = k * prod(n_reactants)`` with the *explicit* reactants only.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

AVOGADRO = 6.02214076e23          # 1/mol
R_GAS = 8.31446261815324          # J/mol/K
K_BOLTZMANN = 1.380649e-23        # J/K
P_STANDARD = 1.0e5                # Pa, standard state used for the equilibrium constant
P_ATM = 101325.0                  # Pa, Cantera's default reference pressure of NASA polynomials


# --------------------------------------------------------------------------
# YAML loading (YAML 1.2 behaviour, as in Cantera)
# --------------------------------------------------------------------------
class _Loader(yaml.SafeLoader):
    """SafeLoader following YAML 1.2: only true/false are booleans (so a species called
    ``NO`` stays a string) and ``1e+08`` without a decimal point is a float."""


_Loader.yaml_implicit_resolvers = {
    k: [(tag, rx) for tag, rx in v if tag != "tag:yaml.org,2002:bool"]
    for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF"))
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float", re.compile(r"^[-+]?[0-9][0-9_]*[eE][-+]?[0-9]+$"), list("-+0123456789"))


# --------------------------------------------------------------------------
# Units
# --------------------------------------------------------------------------
_LENGTH_CM = {"m": 100.0, "cm": 1.0, "mm": 0.1, "km": 1e5}
_TIME_S = {"s": 1.0, "ms": 1e-3, "min": 60.0, "hr": 3600.0, "h": 3600.0}
_QUANTITY_MOL = {"mol": 1.0, "kmol": 1e3, "molec": 1.0 / AVOGADRO, "molecule": 1.0 / AVOGADRO}
_PRESSURE_PA = {"Pa": 1.0, "kPa": 1e3, "MPa": 1e6, "bar": 1e5, "atm": P_ATM, "torr": 101325.0 / 760.0}
_ENERGY_J = {"J": 1.0, "kJ": 1e3, "cal": 4.184, "kcal": 4184.0, "eV": 1.602176634e-19 * AVOGADRO}

_NUMBER = re.compile(r"^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(.*?)\s*$")


def _split_quantity(value):
    """``"10 kcal/mol"`` -> (10.0, "kcal/mol"); plain numbers -> (value, "")."""
    if isinstance(value, (int, float)):
        return float(value), ""
    m = _NUMBER.match(str(value))
    if not m:
        raise ValueError(f"cannot read number '{value}'")
    return float(m.group(1)), m.group(2)


def _energy_per_mol(unit: str) -> float:
    """Factor turning an activation energy in ``unit`` (J/kmol, kcal/mol, K, ...) into J/mol."""
    if unit == "K":
        return R_GAS
    if "/" in unit:
        e, q = unit.split("/", 1)
        if e in _ENERGY_J and q in _QUANTITY_MOL:
            return _ENERGY_J[e] / _QUANTITY_MOL[q]
    raise NotImplementedError(f"activation-energy unit '{unit}' is not supported")


@dataclass
class Units:
    length_cm: float = 100.0              # Cantera default: m
    time_s: float = 1.0
    quantity_mol: float = 1e3             # Cantera default: kmol
    ea_unit: str = "J/kmol"               # Cantera default

    @classmethod
    def from_block(cls, block: dict | None) -> "Units":
        u = cls()
        block = block or {}
        if "length" in block:
            u.length_cm = _LENGTH_CM[block["length"]]
        if "time" in block:
            u.time_s = _TIME_S[block["time"]]
        if "quantity" in block:
            u.quantity_mol = _QUANTITY_MOL[block["quantity"]]
        if "activation-energy" in block:
            u.ea_unit = str(block["activation-energy"])
        elif "energy" in block:
            u.ea_unit = f"{block['energy']}/{block.get('quantity', 'kmol')}"
        return u

    def energy(self, value) -> float:
        """Activation energy -> J/mol (a plain number uses the file's unit)."""
        v, unit = _split_quantity(value)
        return v * _energy_per_mol(unit or self.ea_unit)

    def pressure(self, value) -> float:
        """Pressure -> Pa (a plain number is already in Pa, Cantera's default)."""
        v, unit = _split_quantity(value)
        return v * _PRESSURE_PA[unit or "Pa"]

    def rate_factor(self, order: int) -> float:
        """Factor taking ``A`` of a rate coefficient of the given order to cm3/molecule/s."""
        return (self.length_cm**3 / self.quantity_mol / AVOGADRO) ** (order - 1) / self.time_s


# --------------------------------------------------------------------------
# Rate-coefficient evaluators; all return the effective k in cm3/molecule/s units
# --------------------------------------------------------------------------
@dataclass
class Arrhenius:
    A: float          # already in cm3/molecule/s units
    b: float
    Ea: float         # J/mol

    def __call__(self, T):
        T = np.asarray(T, dtype=float)
        return self.A * T**self.b * np.exp(-self.Ea / (R_GAS * T))


def _arrhenius(d: dict, units: Units, order: int) -> Arrhenius:
    A, a_unit = _split_quantity(d["A"])
    if a_unit:
        raise NotImplementedError(f"units on the pre-exponential factor ('{d['A']}') are not supported; "
                                  "use the file's units block")
    return Arrhenius(A * units.rate_factor(order), float(d.get("b", 0.0)), units.energy(d.get("Ea", 0.0)))


@dataclass
class ElementaryRate:
    arr: Arrhenius

    def __call__(self, T, P, M):
        return self.arr(T)


@dataclass
class ThreeBodyRate:
    arr: Arrhenius

    def __call__(self, T, P, M):
        return self.arr(T) * np.asarray(M, dtype=float)


@dataclass
class FalloffRate:
    low: Arrhenius                 # k0, units of order n+1
    high: Arrhenius                # k_inf, order n
    troe: tuple | None = None      # (A, T3, T1, T2 or None)
    broadening: tuple | None = None   # (c, n, d) replacing Troe's c = -0.4-0.67 log Fc, n = 0.75-1.27 log Fc, d = 0.14

    def __call__(self, T, P, M):
        T = np.asarray(T, dtype=float)
        k0, kinf = self.low(T), self.high(T)
        Pr = np.maximum(k0 * np.asarray(M, dtype=float) / kinf, 1e-300)
        k = kinf * Pr / (1.0 + Pr)
        if self.troe is None:
            return k
        a, t3, t1, t2 = self.troe
        fcent = (1.0 - a) * np.exp(-T / t3) + a * np.exp(-T / t1)
        if t2 is not None:
            fcent = fcent + np.exp(-t2 / T)
        lfc = np.log10(fcent)
        c, n, d = self.broadening if self.broadening is not None else (-0.4 - 0.67 * lfc, 0.75 - 1.27 * lfc, 0.14)
        f1 = (np.log10(Pr) + c) / (n - d * (np.log10(Pr) + c))
        return k * 10.0 ** (lfc / (1.0 + f1**2))


@dataclass
class PlogRate:
    pressures: np.ndarray                  # Pa, ascending, unique
    entries: list                          # per pressure: list of Arrhenius terms (summed)

    def __call__(self, T, P, M):
        scalar = np.ndim(T) == 0 and np.ndim(P) == 0
        T = np.atleast_1d(np.asarray(T, dtype=float))
        P = np.broadcast_to(np.atleast_1d(np.asarray(P, dtype=float)), T.shape)
        lnk = np.stack([np.log(sum(a(T) for a in terms)) for terms in self.entries])   # (nP, nlayer)
        lnp = np.log(self.pressures)
        if len(lnp) == 1:
            out = np.exp(lnk[0])
        else:
            j = np.clip(np.searchsorted(lnp, np.log(P), side="right") - 1, 0, len(lnp) - 2)
            lay = np.arange(T.size).reshape(T.shape)
            w = np.clip((np.log(P) - lnp[j]) / (lnp[j + 1] - lnp[j]), 0.0, 1.0)   # clamp outside the range
            out = np.exp(lnk[j, lay] + w * (lnk[j + 1, lay] - lnk[j, lay]))
        return out[0] if scalar else out


@dataclass
class ChebyshevRate:
    t_range: tuple             # K
    p_range: tuple             # Pa
    coeffs: np.ndarray         # (nT, nP)
    factor: float              # unit conversion of 10**log10(k)

    def __call__(self, T, P, M):
        T = np.asarray(T, dtype=float)
        P = np.broadcast_to(np.asarray(P, dtype=float), T.shape)
        t0, t1 = self.t_range
        p0, p1 = np.log10(self.p_range[0]), np.log10(self.p_range[1])
        tt = (2.0 / T - 1.0 / t0 - 1.0 / t1) / (1.0 / t1 - 1.0 / t0)
        pp = (2.0 * np.log10(P) - p0 - p1) / (p1 - p0)
        tt, pp = np.clip(tt, -1.0, 1.0), np.clip(pp, -1.0, 1.0)     # clamp outside the fitted range
        return self.factor * 10.0 ** np.polynomial.chebyshev.chebval2d(tt, pp, self.coeffs)


# --------------------------------------------------------------------------
# Thermodynamics
# --------------------------------------------------------------------------
@dataclass
class NASA:
    """NASA polynomials in the nine-coefficient form ``a = [a-2, a-1, a0, a1, a2, a3, a4, b1, b2]``::

        Cp/R = a-2 T^-2 + a-1 T^-1 + a0 + a1 T + a2 T^2 + a3 T^3 + a4 T^4
        H/RT = -a-2 T^-2 + a-1 ln(T)/T + a0 + a1 T/2 + a2 T^2/3 + a3 T^3/4 + a4 T^4/5 + b1/T
        S/R  = -a-2 T^-2/2 - a-1/T + a0 ln(T) + a1 T + a2 T^2/2 + a3 T^3/3 + a4 T^4/4 + b2

    The seven-coefficient form (``NASA7``) is the special case a-2 = a-1 = 0; use :meth:`from_nasa7`.
    """
    t_bounds: np.ndarray        # (npoly + 1,) K
    coeffs: np.ndarray          # (npoly, 9)
    p_ref: float = P_ATM        # Pa; pressure of the standard state of the polynomials

    @classmethod
    def from_nasa7(cls, t_bounds, coeffs7, p_ref: float = P_ATM) -> "NASA":
        c7 = np.asarray(coeffs7, dtype=float)
        pad = np.zeros((c7.shape[0], 2))
        return cls(np.asarray(t_bounds, dtype=float), np.hstack([pad, c7]), p_ref)

    def g_rt(self, T) -> np.ndarray:
        """Dimensionless Gibbs energy ``G/(R T)`` of the pure gas at ``P_STANDARD``."""
        T = np.asarray(T, dtype=float)
        # at exactly a range boundary the lower polynomial is used (Cantera's convention); outside the
        # overall range the nearest polynomial is extrapolated
        j = np.clip(np.searchsorted(self.t_bounds, T, side="left") - 1, 0, len(self.coeffs) - 1)
        am2, am1, a0, a1, a2, a3, a4, b1, b2 = np.moveaxis(self.coeffs[j], -1, 0)         # each (...)
        h_rt = (-am2 / T**2 + am1 * np.log(T) / T + a0 + a1 * T / 2 + a2 * T**2 / 3 + a3 * T**3 / 4
                + a4 * T**4 / 5 + b1 / T)
        s_r = (-am2 / (2 * T**2) - am1 / T + a0 * np.log(T) + a1 * T + a2 * T**2 / 2 + a3 * T**3 / 3
               + a4 * T**4 / 4 + b2)
        return h_rt - s_r + np.log(P_STANDARD / self.p_ref)


@dataclass
class Species:
    name: str
    composition: dict
    thermo: NASA | None = None


# --------------------------------------------------------------------------
# Reactions
# --------------------------------------------------------------------------
@dataclass
class Reaction:
    index: int                      # 1-based position in the file
    equation: str
    reactants: tuple                # species names, repeated by stoichiometry
    products: tuple
    reversible: bool
    kind: str                       # elementary | three-body | falloff | pressure-dependent | Chebyshev
    rate: object
    duplicate: bool = False
    efficiencies: dict = field(default_factory=dict)   # third-body collision efficiencies
    default_efficiency: float = 1.0

    @property
    def has_third_body(self) -> bool:
        return self.kind in ("three-body", "falloff")

    def forward(self, T, P, M):
        """Effective forward rate coefficient [cm3/molecule/s]^(n-1)/s, including M where needed."""
        return self.rate(T, P, M)


_ARROWS = re.compile(r"\s+(<=>|=>|=)\s+")
_COLLIDER = re.compile(r"\(\s*\+\s*(\S+?)\s*\)\s*$")
_COEFF = re.compile(r"^(\d+(?:\.\d+)?)\s+(\S+)$")


def _parse_side(side: str):
    """-> (species list, falloff collider or None, explicit 'M' present)."""
    side = side.strip()
    collider = None
    m = _COLLIDER.search(side)
    if m:
        collider = m.group(1)
        side = side[: m.start()].strip()
    names, has_m = [], False
    for tok in re.split(r"\s+\+\s+", side):
        tok = tok.strip()
        c = _COEFF.match(tok)
        if c:
            nu = float(c.group(1))
            if nu != int(nu):
                raise NotImplementedError(f"non-integer stoichiometry in '{tok}'")
            names += [c.group(2)] * int(nu)
        elif tok == "M":
            has_m = True
        else:
            names.append(tok)
    return names, collider, has_m


def parse_equation(eq: str):
    """-> (reactants, products, reversible, third_body_kind) with kind in {None, 'M', 'falloff'}."""
    parts = _ARROWS.split(eq.strip(), maxsplit=1)
    if len(parts) != 3:
        raise ValueError(f"cannot parse reaction equation '{eq}'")
    lhs, arrow, rhs = parts
    r, rc, rm = _parse_side(lhs)
    p, pc, pm = _parse_side(rhs)
    if rc is not None or pc is not None:
        if rc is None or pc is None or rc.upper() != pc.upper():
            raise ValueError(f"falloff reaction needs the same collider on both sides: '{eq}'")
        tb = "falloff"
    elif rm or pm:
        tb = "M"
    else:
        tb = None
    return tuple(r), tuple(p), arrow != "=>", tb


def falloff_collider(eq: str):
    """Name of the explicit collider of a falloff equation, e.g. ``N2`` in ``A + B (+N2) <=> C (+N2)``;
    ``None`` for the generic ``(+M)``."""
    parts = _ARROWS.split(eq.strip(), maxsplit=1)
    c = _parse_side(parts[0])[1] if len(parts) == 3 else None
    return None if c is None or c.upper() == "M" else c


_UNSUPPORTED_KEYS = ("orders", "nonreactant-orders", "sticking-species", "coverage-dependencies",
                     "sticking", "Motz-Wise")


def _parse_reaction(index: int, d: dict, units: Units) -> Reaction:
    eq = d["equation"]
    reactants, products, reversible, tb = parse_equation(eq)
    for key in _UNSUPPORTED_KEYS:
        if key in d:
            raise NotImplementedError(f"reaction {index} ('{eq}'): '{key}' is not supported")
    rtype = str(d.get("type", "elementary"))
    nr = len(reactants)
    common = dict(index=index, equation=eq, reactants=reactants, products=products,
                  reversible=reversible, duplicate=bool(d.get("duplicate", False)))
    eff = {str(k): float(v) for k, v in (d.get("efficiencies") or {}).items()}
    deff = float(d.get("default-efficiency", 1.0))

    if rtype == "elementary":
        if tb is not None:
            raise ValueError(f"reaction {index} ('{eq}') has a third body but type 'elementary'")
        return Reaction(kind="elementary", rate=ElementaryRate(_arrhenius(d["rate-constant"], units, nr)),
                        **common)
    if rtype == "three-body":
        if tb != "M":
            raise ValueError(f"reaction {index} ('{eq}') is three-body but has no '+ M'")
        return Reaction(kind="three-body", rate=ThreeBodyRate(_arrhenius(d["rate-constant"], units, nr + 1)),
                        efficiencies=eff, default_efficiency=deff, **common)
    if rtype == "falloff":
        if tb != "falloff":
            raise ValueError(f"reaction {index} ('{eq}') is falloff but has no '(+M)'")
        if "SRI" in d:
            raise NotImplementedError(f"reaction {index}: SRI falloff is not supported")
        troe = None
        broadening = None
        if "Troe" in d:
            t = d["Troe"]
            troe = (float(t["A"]), float(t["T3"]), float(t["T1"]), float(t["T2"]) if "T2" in t else None)
            # exochem extension: JPL-style falloff uses c = 0, n = 1, d = 0 (not valid Cantera input)
            if {"c", "n", "d"} & set(t):
                if not {"c", "n", "d"} <= set(t):
                    raise ValueError(f"reaction {index} ('{eq}'): Troe broadening needs all of c, n and d")
                broadening = (float(t["c"]), float(t["n"]), float(t["d"]))
        rate = FalloffRate(_arrhenius(d["low-P-rate-constant"], units, nr + 1),
                           _arrhenius(d["high-P-rate-constant"], units, nr), troe, broadening)
        collider = falloff_collider(eq)
        if collider is not None:           # '(+N2)': the third-body density is [N2] alone
            if eff:
                raise ValueError(f"reaction {index} ('{eq}'): a specific collider cannot have efficiencies")
            eff, deff = {collider: 1.0}, 0.0
        return Reaction(kind="falloff", rate=rate, efficiencies=eff, default_efficiency=deff, **common)
    if rtype == "pressure-dependent-Arrhenius":
        by_p: dict[float, list] = {}
        for ent in d["rate-constants"]:
            by_p.setdefault(units.pressure(ent["P"]), []).append(_arrhenius(ent, units, nr))
        ps = np.array(sorted(by_p))
        return Reaction(kind="pressure-dependent", rate=PlogRate(ps, [by_p[p] for p in ps]), **common)
    if rtype == "Chebyshev":
        tr, pr = d["temperature-range"], d["pressure-range"]
        rate = ChebyshevRate((float(tr[0]), float(tr[1])), (units.pressure(pr[0]), units.pressure(pr[1])),
                             np.array(d["data"], dtype=float), units.rate_factor(nr))
        return Reaction(kind="Chebyshev", rate=rate, **common)
    raise NotImplementedError(f"reaction {index} ('{eq}'): reaction type '{rtype}' is not supported")


def _parse_thermo(d: dict | None, name: str) -> NASA | None:
    if not d:
        return None
    model = d.get("model", "")
    ncoef = {"NASA7": 7, "NASA9": 9}.get(model)
    if ncoef is None:
        raise NotImplementedError(f"species {name}: thermo model '{model}' is not supported (NASA7 and NASA9 only)")
    tb = np.array([float(t) for t in d["temperature-ranges"]])
    coeffs = np.array([[float(c) for c in row] for row in d["data"]])
    if coeffs.shape != (len(tb) - 1, ncoef):
        raise ValueError(f"species {name}: {model} data do not match the temperature ranges")
    p_ref = Units().pressure(d["reference-pressure"]) if "reference-pressure" in d else P_ATM
    return NASA.from_nasa7(tb, coeffs, p_ref) if ncoef == 7 else NASA(tb, coeffs, p_ref)


# --------------------------------------------------------------------------
# The mechanism
# --------------------------------------------------------------------------
class Mechanism:
    """Species and reactions of one gas phase."""

    def __init__(self, species: list[Species], reactions: list[Reaction], units: Units):
        self.species = {s.name: s for s in species}
        self.reactions = reactions
        self.units = units
        for rx in reactions:
            for name in rx.reactants + rx.products:
                if name not in self.species:
                    raise ValueError(f"reaction {rx.index} ('{rx.equation}') uses unknown species '{name}'")

    @property
    def species_names(self) -> list[str]:
        return list(self.species)

    # ------------------------------------------------------------------
    def gibbs_rt(self, name: str, T) -> np.ndarray:
        th = self.species[name].thermo
        if th is None:
            raise ValueError(f"species '{name}' has no thermodynamic data")
        return th.g_rt(T)

    def equilibrium_constant(self, rx: Reaction, T) -> np.ndarray:
        """Kc of ``rx`` in (cm-3)^(n_products - n_reactants) at the temperature array ``T`` [K]."""
        T = np.asarray(T, dtype=float)
        dg = sum(self.gibbs_rt(n, T) for n in rx.products) - sum(self.gibbs_rt(n, T) for n in rx.reactants)
        dn = len(rx.products) - len(rx.reactants)
        c0 = P_STANDARD / (K_BOLTZMANN * T) * 1e-6          # standard-state number density [cm-3]
        return np.exp(-dg) * c0**dn

    def reverse(self, rx: Reaction, kf, T) -> np.ndarray:
        """Reverse rate coefficient from detailed balance (zeros if the reaction is irreversible)."""
        if not rx.reversible:
            return np.zeros_like(np.asarray(kf, dtype=float))
        return np.asarray(kf) / self.equilibrium_constant(rx, T)

    @staticmethod
    def third_body_density(rx: Reaction, n_by_name: dict, total: float | np.ndarray):
        """Effective third-body concentration ``sum_i eff_i n_i`` for reactions with a collision partner.

        ``total`` is the total number density; species missing from ``n_by_name`` get the default
        efficiency (their density is part of ``total``)."""
        m = rx.default_efficiency * total
        for name, e in rx.efficiencies.items():
            if name in n_by_name:
                m = m + (e - rx.default_efficiency) * n_by_name[name]
        return m


def _phase_reaction_sections(doc: dict, phase: dict | None):
    """Names of the top-level reaction lists that belong to ``phase``."""
    if phase is None or "reactions" not in phase:
        return None
    r = phase["reactions"]
    if r == "all":
        return None
    return [r] if isinstance(r, str) else list(r)


def load_mechanism(path: str | Path, phase: str | None = None) -> Mechanism:
    """Read an RMG/Cantera YAML file.  ``phase`` selects a gas phase by name (default: the first
    ``ideal-gas`` phase, or the whole file when it declares no phases)."""
    doc = yaml.load(Path(path).read_text(), Loader=_Loader)
    units = Units.from_block(doc.get("units"))

    ph = None
    for p in doc.get("phases") or []:
        if (phase is None and str(p.get("thermo", "")) == "ideal-gas") or p.get("name") == phase:
            ph = p
            break
    if phase is not None and ph is None:
        raise ValueError(f"phase '{phase}' not found in {path}")

    wanted = None
    if ph is not None and isinstance(ph.get("species"), list) and all(isinstance(s, str) for s in ph["species"]):
        wanted = list(ph["species"])
    species = []
    for s in doc.get("species") or []:
        if wanted is not None and s["name"] not in wanted:
            continue
        species.append(Species(str(s["name"]), {str(k): float(v) for k, v in (s.get("composition") or {}).items()},
                               _parse_thermo(s.get("thermo"), str(s["name"]))))
    if wanted is not None:        # keep the phase's order
        order = {n: i for i, n in enumerate(wanted)}
        species.sort(key=lambda s: order[s.name])

    sections = _phase_reaction_sections(doc, ph)
    raw: list = []
    if sections is None:
        raw = list(doc.get("reactions") or [])
    else:
        for sec in sections:
            raw += list(doc.get(sec) or [])
    reactions = [_parse_reaction(i, d, units) for i, d in enumerate(raw, start=1)]
    return Mechanism(species, reactions, units)
