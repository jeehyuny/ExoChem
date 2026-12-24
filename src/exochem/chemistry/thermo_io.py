"""Readers for thermodynamic data that is not in a Cantera YAML.

* :func:`read_chemkin_therm`  -- the ``THERM`` block of a Chemkin input file (NASA-7, per-species breakpoint,
  high-temperature range listed first), as written by RMG.
* :func:`read_nasa9_table`    -- a plain table with one row of 18 numbers per species (two NASA-9 blocks
  ``[a-2, a-1, a0, a1, a2, a3, a4, b1, b2]``, low-T block first) and a single common breakpoint.
* :func:`continuity_report`   -- how well the two ranges agree at the breakpoint.
"""
from __future__ import annotations

import re

import numpy as np

from .mechanism import NASA

_NUM = re.compile(r"[-+]?\d*\.?\d+(?:[EeDd][-+]?\d+)?")
_HEAD = re.compile(r"[GLSgls]\s+(\d+\.\d*)\s+(\d+\.\d*)(?:\s+(\d+\.\d*))?")


def _floats(line: str, start: int, n: int) -> list:
    """``n`` fixed-width (15 character) Chemkin numbers from ``line`` beginning at column ``start``."""
    out = []
    for k in range(n):
        field = line[start + 15 * k: start + 15 * (k + 1)].strip()
        out.append(float(field.replace("D", "E").replace("d", "e")) if field else 0.0)
    return out


def read_chemkin_therm(path) -> dict:
    """-> ``{label: NASA}`` for every species in the ``THERM`` block of a Chemkin file."""
    with open(path) as f:
        lines = f.read().splitlines()
    try:
        i = next(k for k, ln in enumerate(lines) if ln.strip().upper().startswith("THERM"))
    except StopIteration:
        raise ValueError(f"{path}: no THERM block") from None
    i += 1
    # optional default-temperature line: three numbers only
    while i < len(lines) and not lines[i].strip():
        i += 1
    if len(_NUM.findall(lines[i])) == 3 and not re.search(r"[A-Za-z]", lines[i]):
        i += 1

    out = {}
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if s.upper() == "END":
            break
        if not s or s.startswith("!"):
            i += 1
            continue
        if len(ln) < 80 or ln[79] != "1":                 # not the first line of a record
            i += 1
            continue
        label = ln[:18].split()[0]
        m = None
        for m in _HEAD.finditer(ln[:79]):
            pass                          # phase letter, then T_low T_high [T_mid]
        if m is None:
            raise ValueError(f"{path}: cannot read temperature ranges for {label} (line {i + 1})")
        t_low, t_high = float(m.group(1)), float(m.group(2))
        t_mid = float(m.group(3)) if m.group(3) else 1000.0
        l2, l3, l4 = lines[i + 1], lines[i + 2], lines[i + 3]
        for n, rec in enumerate((l2, l3, l4), start=2):
            if len(rec) < 80 or rec[79] != str(n):
                raise ValueError(f"{path}: malformed THERM record for {label} (line {i + n})")
        c = _floats(l2, 0, 5) + _floats(l3, 0, 5) + _floats(l4, 0, 4)    # 14 numbers
        high, low = c[:7], c[7:]
        out[label] = NASA.from_nasa7([t_low, t_mid, t_high], [low, high])
        i += 4
    return out


def read_nasa9_table(path, names, t_mid: float = 1000.0, t_low: float = 200.0,
                     t_high: float = 6000.0) -> dict:
    """-> ``{name: NASA}`` from rows of 18 numbers, in the order of ``names``.

    Each row is ``[a-2 ... b2]`` for the low-temperature range followed by the same for the high range.
    """
    rows = []
    with open(path) as f:
        for ln in f:
            if ln.strip() and not ln.lstrip().startswith(("#", "!", "%")):
                rows.append([float(x) for x in _NUM.findall(ln)])
    names = list(names)
    if len(rows) != len(names):
        raise ValueError(f"{path}: {len(rows)} rows but {len(names)} species names")
    out = {}
    for nm, r in zip(names, rows):
        if len(r) != 18:
            raise ValueError(f"{path}: row for {nm} has {len(r)} numbers, expected 18")
        out[nm] = NASA(np.array([t_low, t_mid, t_high]), np.array(r).reshape(2, 9))
    return out


def continuity_report(thermo: dict, tol: float = 1e-3) -> list:
    """Species whose two polynomial ranges disagree at the breakpoint by more than ``tol`` (relative, G/RT).

    -> ``[(name, T_mid, |dG/RT|)]`` sorted by decreasing mismatch.
    """
    bad = []
    for nm, n in thermo.items():
        if len(n.coeffs) < 2:
            continue
        tm = n.t_bounds[1]
        lo, hi = NASA(n.t_bounds[:2], n.coeffs[:1], n.p_ref), NASA(n.t_bounds[1:3], n.coeffs[1:2], n.p_ref)
        d = abs(float(lo.g_rt(tm)) - float(hi.g_rt(tm)))
        if d > tol * max(1.0, abs(float(lo.g_rt(tm)))):
            bad.append((nm, float(tm), d))
    return sorted(bad, key=lambda x: -x[2])
