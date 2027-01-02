"""Runs PLATON on a model result.  Executed as a script, in an interpreter that has PLATON installed
(``python _platon_worker.py input.npz output_dir``); it needs nothing but numpy and PLATON, so it can run in a
different environment from the model.  PLATON is only called, never copied (it is GPL-3.0 licensed).
"""
import sys

import numpy as np

def platon_key(name: str, found: str, molecules: set, known) -> str:
    """The PLATON species that model species ``name`` stands for, or "" if PLATON has none.

    ``found`` comes from the structure match (``exochem.spectrum.platon_names``).  The label is used only where the
    structure cannot decide: it is unknown ("?"), or PLATON has a molecule that the match table does not describe
    (an opacity added by the user).
    """
    if found not in ("", "?"):
        return found if found in known else ""
    if name in known and (found == "?" or name not in molecules):
        return name
    return ""


def fit_haze(model, data, err, fit_offset: bool, group=None):
    """Scattering factor and slope that best fit the data.  ``model(factor, slope)`` gives the depths in the data bins.

    The cross section is factor x Rayleigh x (wavelength / reference)^-slope, so the reference wavelength is degenerate
    with the factor and stays fixed.  With ``fit_offset`` the model is shifted as in the final comparison: error-weighted mean residual
    zero, for each instrument (``group``) separately.
    """
    from scipy.optimize import least_squares

    group = np.zeros(len(data), int) if group is None else np.asarray(group)

    def residual(q):
        r = data - model(10.0 ** q[0], q[1])
        if fit_offset:
            for g in np.unique(group):
                r[group == g] -= np.average(r[group == g], weights=err[group == g] ** -2)
        return r / err

    # several starting points, so that a local minimum is less likely to be returned
    fits = [least_squares(residual, start, bounds=([-2.0, 0.0], [8.0, 8.0]), diff_step=1e-2)
            for start in ((0.0, 4.0), (2.0, 2.0), (4.0, 1.0))]
    best = min(fits, key=lambda f: f.cost)
    return 10.0 ** best.x[0], float(best.x[1])


def main(inp: str, outdir: str) -> int:
    from platon.TP_profile import Profile

    d = np.load(inp, allow_pickle=False)
    names = [str(s) for s in d["names"]]
    found, molecules = [str(s) for s in d["platon_names"]], {str(s) for s in d["molecules"]}
    pressure, temperature, x = d["pressure"], d["temperature"], d["mixing_ratio"]
    kinds = [str(k) for k in d["kinds"]]
    star_radius, planet_mass, planet_radius = float(d["star_radius"]), float(d["planet_mass"]), float(d["planet_radius"])
    t_star = float(d["t_star"])
    bins = d["bins_m"] if "bins_m" in d.files else None              # observed wavelength bins [m], (n, 2)
    scat = dict(add_scattering=bool(d["scat"][0] > 0), scattering_factor=float(d["scat"][0]),
                scattering_slope=float(d["scat"][1]), scattering_ref_wavelength=float(d["scat"][2]))
    remove = [str(s) for s in d["remove"]] if "remove" in d.files else []

    order = np.argsort(pressure)                      # PLATON wants increasing pressure
    profile = Profile(pressure[order], temperature[order])
    report = []
    for kind in kinds:
        if kind == "transit":
            from platon.transit_depth_calculator import TransitDepthCalculator as Calc
        elif kind == "eclipse":
            from platon.eclipse_depth_calculator import EclipseDepthCalculator as Calc
        else:
            raise SystemExit(f"unknown spectrum kind '{kind}' (transit or eclipse)")
        calc = Calc()
        known = calc.atm.master_index
        custom, ignored, renamed, key_of = {}, [], [], {}
        for k, nm in enumerate(names):
            key = platon_key(nm, found[k], molecules, known)
            if key:
                custom[key] = np.ascontiguousarray(custom.get(key, 0.0) + x[order, k], dtype=np.float64)
                key_of[nm] = key
                if key != nm:
                    renamed.append(f"{nm} -> {key}")
            else:
                ignored.append((float(x[:, k].max()), nm))
        if kind == "transit":
            if bins is not None:
                calc.change_wavelength_bins(bins)
            def depths(zero, **haze):
                out = calc.compute_depths(profile, star_radius, planet_mass, planet_radius, logZ=None, CO_ratio=None,
                                          custom_abundances=custom, T_star=t_star, zero_opacities=zero, **haze)
                return np.asarray(out[0]), np.asarray(out[1])

            if "data" in d.files:            # fit the haze to the observed spectrum, then use it for every spectrum
                def model(factor, slope):
                    return depths([""], **{**scat, "add_scattering": True, "scattering_factor": factor,
                                           "scattering_slope": slope})[1]

                factor, slope = fit_haze(model, d["data"], d["data_error"], bool(d["fit_offset"]), d["data_group"])
                scat.update(add_scattering=True, scattering_factor=factor, scattering_slope=slope)
                np.save(f"{outdir}/haze.npy", np.array([factor, slope]))
            # the full spectrum, then one spectrum per molecule whose opacity is switched off
            runs = [("", [""])] + [(m, [key_of.get(m, m)]) for m in remove if key_of.get(m, m) in custom]
            versions = [("", scat)]
            rayleigh = (True, 1.0, 4.0)      # a clear atmosphere: Rayleigh scattering by the gas and no haze
            if (scat["add_scattering"], scat["scattering_factor"], scat["scattering_slope"]) != rayleigh:
                versions.append(("_clear", {**scat, "add_scattering": True, "scattering_factor": 1.0, "scattering_slope": 4.0}))
            for suffix, haze in versions:
                for label, zero in runs:
                    wl, depth = depths(zero, **haze)
                    np.save(f"{outdir}/{kind}{suffix}{'_without_' + label if label else ''}.npy", np.c_[wl, depth])
            skipped = [m for m in remove if key_of.get(m, m) not in custom]
            if skipped:
                report.append("transit: no opacity or no abundance for " + ", ".join(skipped) + " (not removed)")
        else:
            out = calc.compute_depths(profile, star_radius, planet_mass, planet_radius, t_star, logZ=None,
                                      CO_ratio=None, custom_abundances=custom)
            wl, depth = np.asarray(out[0]), np.asarray(out[1])
            np.save(f"{outdir}/{kind}.npy", np.c_[wl, depth])
        report.append(f"{kind}: {len(custom)} species with opacity in PLATON: {' '.join(sorted(custom))}")
        if renamed:
            report.append(f"{kind}: names changed for PLATON (matched by structure): {', '.join(renamed)}")
        top = sorted(ignored, reverse=True)
        report.append(f"{kind}: not known to PLATON (no opacity, ignored), largest mixing ratio first: "
                      + ", ".join(f"{n} ({m:.1e})" for m, n in top if m > 1e-9))
    with open(f"{outdir}/worker_report.txt", "w") as f:
        f.write("\n".join(report) + "\n")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: _platon_worker.py input.npz output_dir")
    sys.exit(main(sys.argv[1], sys.argv[2]))
