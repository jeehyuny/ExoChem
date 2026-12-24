"""Command-line drivers for the collision-limit test (see :mod:`exochem.chemistry.collision`)."""
from __future__ import annotations

from pathlib import Path

from .chemistry.collision import (build_transport, check_collision_limits, collision_limit, rate_of,
                                  read_chemkin_transport, read_transport)
from .config import Config
from .model import Model


def _assembly(cfg: Config):
    from .chemistry.assemble import assemble, read_species_rows
    p = cfg.paths
    if not p.rmg_yaml:
        raise SystemExit("the collision-limit test needs rmg_yaml, manual_yaml and photolysis_dir in paths:")
    from .chemistry.specieslist import ensure_species_list
    path, graphs = ensure_species_list(cfg)
    return assemble(read_species_rows(path), cfg.path(p.rmg_yaml), cfg.path(p.rmg_species),
                    cfg.path(p.manual_yaml), cfg.path(p.manual_species), cfg.path(p.photolysis_dir), graphs=graphs)


def export_species(cfg: Config, output) -> Path:
    """Write ``name`` + RMG adjacency list for every species of the species list."""
    asm = _assembly(cfg)
    out = Path(output)
    out.write_text("\n\n".join(f"{asm.names[n]}\n{asm.graphs[n].to_text()}" for n in sorted(asm.graphs)) + "\n")
    return out


def transport_for(cfg: Config, asm, estimate_file=None):
    """Transport data for the species of ``asm`` from the configured tran.dat files (and an optional estimate file)."""
    est_file = Path(estimate_file) if estimate_file else cfg.path(cfg.paths.rmg_yaml).parent / "transport.txt"
    estimate = read_transport(est_file) if est_file.exists() else {}
    rmg_tab = read_chemkin_transport(cfg.path(cfg.paths.rmg_transport)) if cfg.paths.rmg_transport else {}
    man_tab = read_chemkin_transport(cfg.path(cfg.paths.manual_transport)) if cfg.paths.manual_transport else {}
    return build_transport(asm, rmg_tab, man_tab, estimate)


def run_collision_check(cfg: Config, transport=None, tmin=None, tmax=None, pmin=None, pmax=None, output=None, quiet=False):
    model = Model(cfg)
    asm = model.assembly
    tl, pl = model.atm.tl, model.atm.pl
    tmin, tmax = tmin if tmin is not None else float(tl.min()), tmax if tmax is not None else float(tl.max())
    pmin, pmax = pmin if pmin is not None else float(pl.min()), pmax if pmax is not None else float(pl.max())

    tdata, tsrc = transport_for(cfg, asm, transport)
    if not tdata:
        raise SystemExit("no transport data: set paths.rmg_transport / paths.manual_transport (Chemkin tran.dat) in the "
                         "configuration, or create an estimate with `exochem export-species` and tools/make_transport.py")
    viol, s = check_collision_limits(asm, tdata, tmin, tmax, pmin, pmax)

    out = Path(output) if output else cfg.path(cfg.paths.out_dir) / "CollisionLimit.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    viol.sort(key=lambda v: -v.ratio)
    with open(out, "w") as f:
        f.write(f"# collision-limit test at T = {tmin:.0f}-{tmax:.0f} K, P = {pmin:.3g}-{pmax:.3g} Pa\n")
        f.write("# label\tdirection\tk/k_collision\tT[K]\tP[Pa]\treaction\n")
        for v in viol:
            f.write(f"{v.label}\t{v.direction}\t{v.ratio:.3g}\t{v.t:.0f}\t{v.p:.3g}\t{v.equation}\n")
    if viol:
        plot_violations(viol, asm, tdata, tmin, tmax, out.with_suffix(".png"), dpi=cfg.plots.dpi)
    log = model.network.collision_log
    if log:
        write_corrections(log, out.with_name("CollisionCorrections.txt"))
        plot_corrections(log, out.with_name("CollisionCorrections.png"), dpi=cfg.plots.dpi)
    if not quiet:
        print(f"{s['tested']} thermal reactions tested at T = {tmin:.0f}-{tmax:.0f} K, P = {pmin:.3g}-{pmax:.3g} Pa")
        print(f"{s['passed']} PASS: do not exceed the collision limit")
        print(f"{s['failed']} FAIL: exceed it in at least one direction (worst first, see {out})")
        for v in viol[:10]:
            print(f"  {v.label:12s} {v.direction:7s} x{v.ratio:<9.3g} {v.t:.0f} K {v.p:.2g} Pa  {v.equation}")
        if log:
            from .chemistry.collision import CASE_NAME
            n_by_case = {c: sum(1 for x in log if x.case == c) for c in CASE_NAME}
            print("collision-limit treatment is ON: " + ", ".join(f"{n} {CASE_NAME[c]}" for c, n in n_by_case.items())
                  + " reaction directions (see CollisionCorrections.txt)")
        n_by = {k: sum(v == k for v in tsrc.values()) for k in sorted(set(tsrc.values()))}
        print("transport data from: " + ", ".join(f"{n} {k}" for k, n in n_by.items()))
        if s["no_transport"]:
            print(f"{len(s['no_transport'])} species have no transport data, so their reactions were skipped: "
                  + ", ".join(s["no_transport"][:12]) + (" ..." if len(s["no_transport"]) > 12 else ""))
    return viol, s


def plot_violations(viol, asm, tdata, tmin, tmax, path, n_bars=25, n_curves=6, dpi=600):
    """Left: worst k/k_collision of the most severe reaction directions.  Right: k(T) against the limit for the worst few."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from .chemistry.network import reaction_label

    worst = {}
    for v in viol:                                             # keep the worst condition of each reaction direction
        key = (v.label, v.direction)
        if key not in worst or v.ratio > worst[key].ratio:
            worst[key] = v
    ranked = sorted(worst.values(), key=lambda v: -v.ratio)
    by_label = {reaction_label(t.kind, t.index): t for t in asm.reactions}

    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 8), gridspec_kw=dict(width_ratios=[1.25, 1]))
    top = ranked[:n_bars][::-1]
    colors = {"forward": "#2b6cb0", "reverse": "#c05621"}
    a.barh(range(len(top)), [v.ratio for v in top], color=[colors[v.direction] for v in top])
    a.set_yticks(range(len(top)))
    a.set_yticklabels([f"{v.label} {v.direction[0]}: {v.equation}"[:62] for v in top], fontsize=8)
    a.axvline(1, color="k", lw=1)
    a.set_xscale("log")
    a.set_xlabel("worst  k / k_collision  over the T-P range")
    a.set_title(f"{len(worst)} reaction directions exceed the collision limit (top {len(top)} shown)")
    a.set_xlim(left=1)
    from matplotlib.patches import Patch
    a.legend(handles=[Patch(color=c, label=d) for d, c in colors.items()], loc="lower right")

    Ts = np.linspace(tmin, tmax, 60)
    for v, c in zip(ranked[:n_curves], plt.cm.tab10.colors):
        t = by_label[v.label]
        k = [rate_of(asm, t, v.direction, T, v.p) for T in Ts]
        side = t.reactants if v.direction == "forward" else t.products
        lim = [collision_limit([tdata[asm.names[n]] for n in side], T) for T in Ts]
        b.plot(Ts, k, color=c, label=f"{v.label} {v.direction[0]} ({v.p:.2g} Pa)")
        b.plot(Ts, lim, color=c, ls="--", lw=1)
    b.set_yscale("log")
    b.set_xlabel("T [K]")
    b.set_ylabel("rate coefficient [cm$^3$ molecule$^{-1}$ s$^{-1}$]")
    b.set_title("worst reactions: k (solid) vs collision limit (dashed)")
    b.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def write_corrections(log, path):
    """One line per corrected reaction direction."""
    import numpy as np

    from .chemistry.collision import CASE_NAME
    with open(path, "w") as f:
        f.write("# collision-limit treatment (see chemistry.collision_limit in the configuration)\n")
        f.write("# treated    = above the limit at the lowest T: rate = k_coll(T) * min(1, k(T_max)/k_coll(T_max)) at every layer\n")
        f.write("# unresolved = above the limit only at the highest T: left unchanged\n")
        f.write("# label\tdirection\ttreatment\tlayers at the limit\tmax k/k_coll before\tmax k/k_coll after\treaction\n")
        for c in sorted(log, key=lambda c: -np.nanmax(c.before / c.limit)):
            f.write(f"{c.label}\t{c.direction}\t{CASE_NAME[c.case]}\t{c.clamped}\t{np.nanmax(c.before / c.limit):.3g}"
                    f"\t{c.max_ratio_after:.3g}\t{c.equation}\n")
    return path


def plot_corrections(log, path, n=6, dpi=600):
    """Rate against temperature (left) and against pressure (right) along the atmosphere, before and after.

    Points are joined in order of pressure, so on the left the line follows the atmosphere's own T-P profile
    (it doubles back where the temperature profile has a minimum) instead of zig-zagging between the two branches.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from .chemistry.collision import TREATED

    treated = [c for c in log if c.case == TREATED]
    treated.sort(key=lambda c: -np.nanmax(c.before / c.limit))
    if not treated:
        return None
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 7))
    for c, col in zip(treated[:n], plt.cm.tab10.colors):
        o = np.argsort(c.p)
        for k, st, lw in ((c.before, ":", 1.0), (c.after, "-", 1.6), (c.limit, "--", 0.8)):
            a.plot(c.t[o], k[o], color=col, ls=st, lw=lw)
            b.plot(k[o], c.p[o], color=col, ls=st, lw=lw, label=f"{c.label} {c.direction[0]}" if st == "-" else None)
    a.set_yscale("log")
    a.set_xlabel("layer temperature [K]")
    a.set_ylabel("rate coefficient [cm$^3$ molecule$^{-1}$ s$^{-1}$]")
    a.set_title("rate vs temperature (along the T-P profile)")
    b.set_xscale("log")
    b.set_yscale("log")
    b.invert_yaxis()
    b.set_xlabel("rate coefficient [cm$^3$ molecule$^{-1}$ s$^{-1}$]")
    b.set_ylabel("pressure [Pa]")
    b.set_title("rate vs pressure (altitude)")
    b.legend(fontsize=8)
    fig.suptitle("collision-limit treatment: before (dotted), after (solid), collision limit (dashed)")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path
