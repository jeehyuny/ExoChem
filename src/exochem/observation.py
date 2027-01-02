"""Reads a measured transmission spectrum.  Files differ from paper to paper, so common column names are recognised,
any other file is described with ``spectrum.observation_columns`` and ``spectrum.observation_units``, and nothing
that changes the numbers (the depth unit above all) is guessed.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# what a column can be -> header names (lower case, without a unit) that mean it beyond doubt
NAMES = {
    "wavelength": ("wavelength", "wave", "wl", "lam", "lambda", "central_wavelength"),
    "half_width": ("wavelength_error", "wavelength_err", "wave_err", "wl_err", "half_width", "bin_half_width"),
    "full_width": ("full_width", "bin_full_width"),
    "bin_low": ("wavemin", "wave_min", "wavelength_min", "bin_low"),
    "bin_high": ("wavemax", "wave_max", "wavelength_max", "bin_high"),
    "depth": ("rp^2", "depth", "transit_depth", "yval", "tr_depth"),
    "rp_rs": ("rp/rs", "rp_rs", "rprs", "rp/r*"),
    "error": ("rp^2_error", "rp/rs_error", "rp_rs_err", "depth_error", "depth_err", "error", "err", "sigma",
              "transit_depth_error", "transit_depth_err"),
    "error_low": ("yerrlow", "depth_err_low", "depth_error_low", "err_low", "error_low", "err_neg"),
    "error_high": ("yerrupp", "depth_err_high", "depth_err_upp", "depth_error_high", "err_high", "error_high", "err_pos"),
    "instrument": ("instrument", "inst", "dataset"),
}
UNITS = {"fraction": 1.0, "percent": 1e-2, "%": 1e-2, "ppm": 1e-6}
WIDTHS = ("half_width", "full_width", "bin_low", "bin_high")


@dataclass
class Observation:
    wavelength: np.ndarray       # bin centres [um], ascending
    half_width: np.ndarray       # half bin width [um]
    depth: np.ndarray            # transit depth, fraction
    error: np.ndarray            # its 1-sigma error, fraction
    instrument: np.ndarray       # instrument name of every point ("" if the file names none)
    summary: str                 # how the file was understood, for the user to check

    @property
    def instruments(self) -> list:
        """Names in order of first appearance (of increasing wavelength)."""
        return list(dict.fromkeys(self.instrument.tolist()))


def _split_unit(header: str):
    """``"Depth (ppm)"`` -> ``("depth", "ppm")``; ``"wave_um"`` -> ``("wave", "um")``."""
    h = header.strip().lower()
    m = re.match(r"^(.*?)\s*[\(\[]\s*([^\)\]]*?)\s*[\)\]]$", h) or re.match(r"^(.*?)_(ppm|percent|um|nm|micron)$", h)
    name, unit = (m.group(1), m.group(2)) if m else (h, "")
    return name.strip().replace(" ", "_"), {"micron": "um", "microns": "um", "µm": "um", "μm": "um"}.get(unit, unit)


def _table(path):
    """Header and rows of a comma-, tab- or space-separated file; ``#`` lines are comments, except that the last one
    is the header if the first other line is already numbers."""
    lines, comment = [], ""
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if line.lstrip().startswith("#"):
            if not lines and line.strip("# \t"):
                comment = line.lstrip("# \t")
        elif line.strip():
            lines.append(line)
    if not lines:
        raise SystemExit(f"{path}: no data")

    def split(line):
        for d in ("\t", ","):
            if d in line:
                return [v.strip() for v in next(csv.reader([line], delimiter=d))]
        return re.findall(r"[^\s\(\[]+(?:\s*[\(\[][^\)\]]*[\)\]])?", line)   # "depth (%)" is one name

    def is_number(v):
        try:
            float(v)
            return True
        except ValueError:
            return False

    if is_number(split(lines[0])[0]):
        if not comment:
            raise SystemExit(f"{path}: the file needs a header row naming the columns")
        header, body = split(comment), lines
    else:
        header, body = split(lines[0]), lines[1:]
    rows = [split(line) for line in body]
    if not rows:
        raise SystemExit(f"{path}: no data rows")
    if any(len(r) != len(header) for r in rows):
        raise SystemExit(f"{path}: the header names {len(header)} columns ({', '.join(header)}), "
                         "but not every row has that many values")
    return header, rows


def _find_columns(path, header, mapping) -> dict:
    """what -> column index, from the user's mapping first and then from the known names."""
    names = [_split_unit(h)[0] for h in header]
    found = {}
    for what, column in (mapping or {}).items():
        if what not in NAMES:
            raise SystemExit(f"spectrum.observation_columns: unknown entry '{what}' (use {', '.join(NAMES)})")
        hits = [i for i, h in enumerate(header) if h.strip().lower() == str(column).strip().lower()]
        hits = hits or [i for i, n in enumerate(names) if n == _split_unit(str(column))[0]]
        if len(hits) != 1:
            raise SystemExit(f"{path}: no single column named '{column}' (columns: {', '.join(header)})")
        found[what] = hits[0]
    width_mapped = any(w in found for w in WIDTHS)
    for what, known in NAMES.items():
        if what in found or (width_mapped and what in WIDTHS):
            continue
        hits = [i for i, n in enumerate(names) if n in known and i not in found.values()]
        if len(hits) > 1:
            raise SystemExit(f"{path}: {', '.join(header[i] for i in hits)} could all be '{what}'; "
                             "say which in spectrum.observation_columns")
        if hits:
            found[what] = hits[0]
    return found


def _half_widths(wl: np.ndarray, instrument: np.ndarray) -> np.ndarray:
    """Bin half widths for a file that gives none: half the smaller gap to the neighboring points of the same
    instrument (NaN for a point without a neighbor, which is then dropped)."""
    hw = np.full(len(wl), np.nan)
    for name in np.unique(instrument):
        rows = np.nonzero((instrument == name) & np.isfinite(wl))[0]
        centers, where = np.unique(wl[rows], return_inverse=True)
        if len(centers) > 1:
            gap = np.diff(centers)
            hw[rows] = 0.5 * np.minimum(np.r_[gap[0], gap], np.r_[gap, gap[-1]])[where]
    return hw


def read_observation(path, columns: dict | None = None, units: str = "") -> Observation:
    """A measured transmission spectrum, converted to um and depth as a fraction.

    ``columns`` maps what a column is (:data:`NAMES`) to its name in the file; ``units`` is ``fraction``, ``percent``
    or ``ppm`` for the depth and its errors.
    """
    header, rows = _table(path)
    col = _find_columns(path, header, columns)
    help_ = f"\n  columns in the file: {', '.join(header)}\n  name them in spectrum.observation_columns"

    def numbers(what):
        out = np.full(len(rows), np.nan)
        for k, r in enumerate(rows):
            v = r[col[what]]
            if v.lower() not in ("", "nan", "none", "--"):
                try:
                    out[k] = float(v)
                except ValueError:
                    raise SystemExit(f"{path}: '{v}' in column {header[col[what]]} is not a number") from None
        return out

    def scale_to_um(what):
        unit = _split_unit(header[col[what]])[1]
        return 1e-3 if unit == "nm" else 1.0

    # wavelength bins
    filled = False
    if "bin_low" in col and "bin_high" in col:
        lo, hi = numbers("bin_low") * scale_to_um("bin_low"), numbers("bin_high") * scale_to_um("bin_high")
        wl = numbers("wavelength") * scale_to_um("wavelength") if "wavelength" in col else 0.5 * (lo + hi)
        hw = 0.5 * (hi - lo)
    elif "wavelength" in col and ("half_width" in col or "full_width" in col):
        what = "half_width" if "half_width" in col else "full_width"
        wl = numbers("wavelength") * scale_to_um("wavelength")
        hw = numbers(what) * scale_to_um(what) * (1.0 if what == "half_width" else 0.5)
    elif "wavelength" in col and not any(w in col for w in WIDTHS):
        wl = numbers("wavelength") * scale_to_um("wavelength")
        inst = [r[col["instrument"]] for r in rows] if "instrument" in col else [""] * len(rows)
        hw = _half_widths(wl, np.array(inst))
        filled = True
    else:
        raise SystemExit(f"{path}: no wavelength bins: need wavelength with half_width or full_width, or bin_low "
                         f"with bin_high.{help_}")
    if not 0.1 < np.nanmedian(wl) < 100.0:
        raise SystemExit(f"{path}: wavelengths must be in um, or nm if the column name says so, e.g. 'wave (nm)'")

    # depth and error
    if ("depth" in col) == ("rp_rs" in col):
        raise SystemExit(f"{path}: need exactly one of depth or rp_rs.{help_}")
    value = "depth" if "depth" in col else "rp_rs"
    y = numbers(value)
    if "error" in col:
        e = np.abs(numbers("error"))
        errs = ["error"]
    elif "error_low" in col and "error_high" in col:
        e = 0.5 * (np.abs(numbers("error_low")) + np.abs(numbers("error_high")))
        errs = ["error_low", "error_high"]
    else:
        raise SystemExit(f"{path}: need error, or error_low with error_high.{help_}")

    if value == "rp_rs":
        if not 0.0 < np.nanmedian(y) < 1.0:
            raise SystemExit(f"{path}: Rp/Rs must be a plain ratio between 0 and 1")
        depth, err, used = y ** 2, 2.0 * y * e, "Rp/Rs, squared"
    else:
        names = [_split_unit(h)[0] for h in header]
        stated = {_split_unit(header[col[w]])[1] for w in [value] + errs} & set(UNITS)
        if units:
            used = units
        elif len(stated) == 1:
            used = stated.pop()
        elif not columns and names[col["depth"]] == "rp^2":
            used = "fraction"                      # the layout wavelength, wavelength_error, rp^2, rp^2_error
        elif not columns and names[col["depth"]] == "yval":
            used = "ppm"                           # the layout wave, waveMin, waveMax, yval, yerrLow, yerrUpp
        else:
            raise SystemExit(f"{path}: the unit of the depth is not stated; set spectrum.observation_units to "
                             "fraction, percent or ppm")
        if used not in UNITS:
            raise SystemExit(f"spectrum.observation_units: '{used}' is not fraction, percent or ppm")
        depth, err = y * UNITS[used], e * UNITS[used]
    if not 1e-6 < np.nanmedian(depth) < 0.25:
        raise SystemExit(f"{path}: a median transit depth of {np.nanmedian(depth):.3g} is not plausible; "
                         f"check the unit (read as {used})")

    inst = np.array([r[col["instrument"]] for r in rows] if "instrument" in col else [""] * len(rows))
    ok = np.isfinite(wl) & np.isfinite(hw) & (hw > 0) & np.isfinite(depth) & np.isfinite(err) & (err > 0)
    if not ok.any():
        raise SystemExit(f"{path}: no usable rows (finite values, positive bin width and error)")
    keep = np.nonzero(ok)[0]
    keep = keep[np.argsort(wl[keep], kind="stable")]
    wl, hw, depth, err, inst = wl[keep], hw[keep], depth[keep], err[keep], inst[keep]

    summary = (f"{len(wl)} points" + (f" ({len(rows) - len(wl)} rows dropped)" if len(wl) < len(rows) else "")
               + f", {wl.min():.3g}-{wl.max():.3g} um, depth {depth.min() * 1e6:.0f}-{depth.max() * 1e6:.0f} ppm, "
               f"median error {np.median(err) * 1e6:.0f} ppm; read "
               + ", ".join(f"{k}={header[i]}" for k, i in col.items()) + f"; unit: {used}"
               + ("; no bin widths in the file: taken from the spacing of the points" if filled else ""))
    return Observation(wl, hw, depth, err, inst, summary)
