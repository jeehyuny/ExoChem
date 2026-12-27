"""Figures for monitoring a run (ports of the MATLAB ``Figure_scenario_*`` and ``checkrate_*`` scripts).

Every figure is written as a PNG into ``<out_dir>/plots/`` and overwritten at each update, so you
can keep the images open in an editor while the model runs.  Solid lines are the current state;
dashed lines are the "initial" state of the run or, if ``plots.compare_to`` (a ``Concentration.dat``)
is set, that file, labelled "reference".

=================  ===================================  ===============================
file               MATLAB script                        content
=================  ===================================  ===============================
major              Figure_scenario_compare1a_test       H2 He CO CO2 CH4 NH3 H2S CS2 SO2 OCS HCN
organics           ..._compare1b_test                   C2 hydrocarbons, oxygenates, O/OH
nitrogen           ..._compare1c_test                   nitrogen species
sulfur             ..._compare1d_test                   sulfur species
radicals           ..._compare1e_test                   H, C, CH_x, C2H_x (mbar axis)
minor              ..._compare1i_test                   every species with number >= 112
elements           ..._compare_element                  elemental H, O, N, C, S, He profiles
tp_profile         ..._tp_profile                       temperature-pressure profile
evolution          (new)                                abundances of chosen species vs time
rates_<species>    checkrate_jeehyun                    production/loss budget of a species
=================  ===================================  ===============================

Species are looked up by name in the model's species list; a species that is not part of the model
(not in the RMG/manual YAML or the photolysis files) is left out of its figure.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .chemistry.network import reaction_label  # noqa: E402
from .constants import KBOLTZMANN  # noqa: E402
from .physics.atmosphere import kzz_at  # noqa: E402

# --------------------------------------------------------------------------
# species groups: (title, names, colours, x-limits, y-limits, pressure unit)
# --------------------------------------------------------------------------
_PA = ("Pa", 1.0)
_MBAR = ("mbar", 100.0)

# species of each profile figure; every curve of a figure gets its own colour (see ``_palette``)
GROUPS = {
    "major": dict(
        names=["H2", "He", "H2O", "N2", "CO", "CO2", "CH4", "NH3", "H2S", "CS2", "SO2", "COS", "HCN"],
        xlim=(1e-14, 1), ylim=(1e-1, 1e7), unit=_PA),
    "organics": dict(
        names=["C2H2", "C2H4", "C2H6", "CH2O", "CH3OH", "O2", "O", "OH", "HCCO", "CH2CO", "CH3CO",
               "CH3CHO", "COS", "O3"],
        xlim=(1e-14, 1), ylim=(1e-1, 1e7), unit=_PA),
    "nitrogen": dict(
        names=["N", "NH", "NH2", "N2H2", "N2H4", "NO", "HNO", "HCN", "CH3NH2", "NH2O"],
        xlim=(1e-14, 1), ylim=(1e-1, 1e7), unit=_PA),
    "sulfur": dict(
        names=["S", "S2", "S3", "S4", "S8", "SH", "SO", "SO2", "H2CS", "CS2", "CH3S", "CH3SH", "HSSH", "H2S", "HCS", "CS"],
        xlim=(1e-14, 1), ylim=(1e-1, 1e7), unit=_PA),
    "radicals": dict(
        names=["H", "C", "CH", "CH2", "CH2(S)", "CH3", "C2", "C2H", "C2H3", "C2H5", "CS"],
        xlim=(1e-20, 1), ylim=(1e-3, 1e4), unit=_MBAR),
}
DISPLAY = {"COS": "OCS"}                       # legend names that differ from the species-list name
FIGURE_ALIASES = {"main": "major", "high_std": "minor"}      # old figure names still accepted in plots.figures
ELEMENTS = [("H", "k"), ("O", "b"), ("N", "r"), ("C", "c"), ("S", "m"), ("He", "tab:purple"), ("Cl", "tab:green")]   # composition-file columns + He, Cl


# --------------------------------------------------------------------------
# 20 clearly different colours (black first), then the 40 colours of matplotlib's tab20b and tab20c for the rest
_DISTINCT = ["#000000", "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#bfef45",
             "#9a6324", "#800000", "#469990", "#808000", "#000075", "#fabebe", "#e6beff", "#ffd8b1", "#aaffc3",
             "#808080", "#ffe119"]


def _palette(n: int) -> list:
    """``n`` colours, all different for up to 60 curves: the 20 distinct colours first, then tab20b and tab20c."""
    extra = [matplotlib.colormaps[c](i) for c in ("tab20b", "tab20c") for i in range(20)]
    cols = _DISTINCT + extra
    return [cols[k % len(cols)] for k in range(n)]


def _ratio(xx, P, T):
    """Mixing ratio of every species as in the MATLAB scripts: n / (P / kT)."""
    ntot = P / KBOLTZMANN / T * 1e-6
    return xx / ntot[:, None]


def _axes(title_unit, xlim, ylim, pmax, pmin):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_yaxis()
    if xlim is not None:
        ax.set_xlim(*xlim)
    lo, hi = ylim
    ax.set_ylim(hi if hi is not None else pmax, lo)
    ax.set_xlabel("Mixing Ratio", fontsize=14)
    ax.set_ylabel(f"Pressure [{title_unit}]", fontsize=14)
    ax.tick_params(labelsize=12, which="both")
    ax.minorticks_on()
    return fig, ax


def _positive(v):
    return np.where(v > 0, v, np.nan)


class Monitor:
    """Draws the monitoring figures for one model."""

    def __init__(self, model, out_dir, *, reference=None, rate_species=("H",), rate_transport=False,
                 figures=None):
        self.model = model
        self.atm = model.atm
        self.dir = Path(out_dir) / "plots"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ref = reference                       # dict(xx=(nl,nsp), P=..., T=...) or None
        self.rate_species = tuple(rate_species)
        self.rate_transport = rate_transport
        self.figures = None if figures is None else {FIGURE_ALIASES.get(f, f) for f in figures}
        self.compo = self._load_composition()
        self.evolution = None                      # set by the driver: an exochem.evolution.Recorder

    def _ylim(self, ylim, fac=1.0):
        """Pressure-axis limits ``(top, bottom)``: the range of tp.dat if ``plots.y_from_tp``, else the fixed ``ylim``."""
        if self.model.cfg.plots.y_from_tp:
            return float(self.atm.P.min()) / fac, float(self.atm.P.max()) / fac
        return ylim

    # ---- inputs ---------------------------------------------------------
    def _load_composition(self):
        """Atoms of each element per species (columns of ``ELEMENTS``), counted from the molecular graphs."""
        nsp = self.model.nsp
        compo = np.zeros((nsp, len(ELEMENTS)))
        col = {el: k for k, (el, _) in enumerate(ELEMENTS)}
        for num, adj in self.model.assembly.graphs.items():
            for a in adj.atoms:
                if a.element in col:
                    compo[num - 1, col[a.element]] += 1
        return compo

    def _wanted(self, name):
        return self.figures is None or name in self.figures

    def _name(self, std):
        sp = self.model.species
        for n, s in zip(sp.name, sp.std):
            if int(s) == std:
                return n
        return str(std)

    def _save(self, fig, name, title, tight=True):
        fig.suptitle(title, fontsize=11, y=0.995)
        if tight:
            fig.tight_layout()
        fig.savefig(self.dir / f"{name}.png", dpi=self.model.cfg.plots.dpi, bbox_inches=None if tight else "tight")
        plt.close(fig)

    # ---- profile plots ----------------------------------------------------
    def _std_of(self, name):
        """Density-table column number (1-based) of a species of the model, by name; ``None`` if it is not in the model."""
        sp = self.model.species
        for n, s in zip(sp.name, sp.std):
            if n == name:
                return int(s)
        return None

    def _profiles(self, name, xx, tag):
        g = GROUPS[name]
        atm, ref = self.atm, self.ref
        unit, fac = g["unit"]
        fig, ax = _axes(unit, g["xlim"], self._ylim(g["ylim"], fac), atm.pl.max() / fac, atm.pl.min() / fac)
        mix = _ratio(xx, atm.pl, atm.tl)
        refmix = _ratio(ref["xx"], ref["P"], ref["T"]) if ref is not None else None
        shown = [(nm, self._std_of(nm)) for nm in g["names"]]
        shown = [(nm, s) for nm, s in shown if s is not None]  # species that are not in the mechanism are left out
        for (nm, s), col in zip(shown, _palette(len(shown))):
            ax.plot(_positive(mix[:, s - 1]), atm.pl / fac, color=col, lw=2.5, label=DISPLAY.get(nm, nm))
            if refmix is not None:
                ax.plot(_positive(refmix[:, s - 1]), ref["P"] / fac, color=col, lw=2.5, ls="--")
        self._finish(ax, ref)
        self._save(fig, name, tag)

    def _minor(self, xx, tag):
        atm, ref = self.atm, self.ref
        fig, ax = _axes("Pa", (1e-14, 1), self._ylim((1e-1, 1e7)), atm.pl.max(), atm.pl.min())
        mix = _ratio(xx, atm.pl, atm.tl)
        refmix = _ratio(ref["xx"], ref["P"], ref["T"]) if ref is not None else None
        grouped = {n for g in GROUPS.values() for n in g["names"]}
        rest = [s for s in range(1, xx.shape[1] + 1) if self._name(s) not in grouped and self._name(s) != str(s)]
        for s, col in zip(rest, _palette(len(rest))):
            ax.plot(_positive(mix[:, s - 1]), atm.pl, lw=2.5, label=self._name(s), color=col)
            if refmix is not None:
                ax.plot(_positive(refmix[:, s - 1]), ref["P"], lw=2.5, ls="--", color=col)
        self._finish(ax, ref, ncol=2, fs=8)
        self._save(fig, "minor", tag)

    def _elements(self, xx, tag):
        if self.compo is None:
            return
        atm, ref = self.atm, self.ref
        fig, ax = _axes("Pa", None, self._ylim((1e-1, 1e7)), atm.pl.max(), atm.pl.min())   # H atoms per molecule exceed 1
        for k, (el, col) in enumerate(ELEMENTS):
            ax.plot(_positive((xx @ self.compo[:, k]) / xx.sum(axis=1)), atm.pl, color=col, lw=2.5, label=el)
            if ref is not None:
                ax.plot(_positive((ref["xx"] @ self.compo[:, k]) / ref["xx"].sum(axis=1)), ref["P"],
                        color=col, lw=2.5, ls="--")
        # all gas molecules over P/kT: stays at 1 unless gas is lost or gained
        gas = np.ones(xx.shape[1], dtype=bool)
        if self.model.droplets is not None:
            gas[self.model.std_x[self.model.layout.droplet_x] - 1] = False
        ax.plot(_positive(_ratio(xx[:, gas], atm.pl, atm.tl).sum(axis=1)), atm.pl, color="0.55", lw=2.0, ls=":",
                label="total gas / (P/kT)")
        self._finish(ax, ref)
        self._save(fig, "elements", tag)

    def _tp(self, tag):
        atm, ref = self.atm, self.ref
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.set_yscale("log")
        ax.invert_yaxis()
        ax.plot(atm.tl, atm.pl, lw=2.5, color="C0")          # the profile is an input: one curve
        ax.set_xlabel("Temperature [K]", fontsize=14, color="C0")
        ax.tick_params(axis="x", colors="C0")
        kz = ax.twiny()                                      # eddy diffusion coefficient on the top axis
        kz.plot(kzz_at(self.model.cfg, atm.zl), atm.pl, lw=2.5, color="C3", ls="--")
        kz.set_xscale("log")
        kz.set_xlabel("$K_{zz}$ [cm$^2$ s$^{-1}$]", fontsize=14, color="C3")
        kz.tick_params(axis="x", colors="C3", labelsize=12, which="both")
        ax.set_ylabel("Pressure [Pa]", fontsize=14)
        top, bottom = self._ylim((1e-1, 1e7))
        ax.set_ylim(bottom, top)
        ax.tick_params(labelsize=12, which="both")
        self._save(fig, "tp_profile", tag)

    @staticmethod
    def _finish(ax, ref, ncol=1, fs=11):
        leg = ax.legend(loc="upper left", fontsize=fs, ncol=ncol)
        if ref is not None:
            ax.add_artist(leg)
            ax.legend(handles=[plt.Line2D([], [], color="gray", lw=2.5, label="current"),
                               plt.Line2D([], [], color="gray", lw=2.5, ls="--", label=ref["label"])],
                      loc="lower right", fontsize=fs)

    # ---- reaction budget (checkrate_jeehyun.m) -----------------------------
    def reaction_rates(self, xx, J, std):
        """Signed contribution of every reaction to the net production of species ``std``.

        Returns ``(rate, labels)`` with ``rate`` of shape (nlayer, n_reactions) in cm-3 s-1;
        positive is production.  Multiplicity is counted (2 A -> B removes A twice).
        """
        net = self.model.network
        nsp = net.nsp
        x = np.concatenate([xx, np.ones((xx.shape[0], 1))], axis=1)            # padding column = 1
        rf = net.kf * x[:, net.react[:, 0]] * x[:, net.react[:, 1]] * x[:, net.react[:, 2]]
        rr = net.kr * x[:, net.prod[:, 0]] * x[:, net.prod[:, 1]] * x[:, net.prod[:, 2]]
        r = rf - rr
        col = std - 1
        nu = (net.prod == col).sum(axis=1) - (net.react == col).sum(axis=1)
        hit = np.where(nu != 0)[0]
        rate = r[:, hit] * nu[hit]
        labels = [self._label(reaction_label(net.kind[i], net.std[i]), net.react[i], net.prod[i], nsp) for i in hit]
        J = np.asarray(J)
        if J.size:
            rj = J * xx[:, net.p_react]
            nuj = (net.p_prod == col).sum(axis=1) - (net.p_react == col).astype(int)
            hj = np.where(nuj != 0)[0]
            rate = np.concatenate([rate, rj[:, hj] * nuj[hj]], axis=1)
            labels += [self._label(reaction_label("P", net.p_std[i]), [net.p_react[i]], net.p_prod[i], nsp) for i in hj]
        return rate, labels

    def transport_rate(self, xx, std):
        """Net transport tendency of species ``std`` in every layer [cm-3 s-1]: eddy + molecular diffusion,
        escape at the top, deposition and fluxes at the bottom.  ``None`` for species that are not solved."""
        m = self.model
        hit = np.where(m.std_x == std)[0]
        if hit.size == 0:
            return None
        j = int(hit[0])
        low, dia, upp, src = (np.asarray(a)[:, j] for a in m._tr)
        y = xx[:, m.layout.xcols[j]]
        prev = np.concatenate([[0.0], y[:-1]])
        nxt = np.concatenate([y[1:], [0.0]])
        t = low * prev + dia * y + upp * nxt + src
        if m.fixed[j]:
            t[0] = 0.0                                       # frozen lower boundary
        return t

    def _label(self, tag, react, prod, nsp):
        side = lambda cols: " + ".join(self._name(int(c) + 1) for c in cols if c != nsp)  # noqa: E731
        return f"{tag}  {side(react)} -> {side(prod)}"

    def _rates(self, xx, J, tag, species):
        std = self._resolve(species)
        if std is None:
            warnings.warn(f"plots.rate_species: unknown species '{species}'")
            return
        rate, labels = self.reaction_rates(xx, J, std)
        if rate.shape[1] == 0:
            return
        atm = self.atm
        p_mbar = atm.pl / 100.0
        trans = self.transport_rate(xx, std) if self.rate_transport else None
        if self.rate_transport and trans is None:
            warnings.warn(f"plots.rate_transport: {self._name(std)} is not a solved species; no transport term")
        if trans is not None:
            rate = np.concatenate([rate, trans[:, None]], axis=1)
            labels = labels + ["transport (net)"]
        column = rate.sum(axis=0) * atm.thickl                              # layer-summed, as frate in MATLAB
        order = np.argsort(-np.abs(column))                                  # largest producers AND consumers
        src, snk = np.clip(rate, 0, None).sum(axis=1), np.clip(-rate, 0, None).sum(axis=1)
        self._rate_table(std, labels, column, with_transport=trans is not None)

        fig = plt.figure(figsize=(21, 6))
        outer = fig.add_gridspec(1, 3, wspace=0.28)
        ax0 = fig.add_subplot(outer[0])
        inner = outer[1].subgridspec(1, 2, wspace=0.0)
        axL = fig.add_subplot(inner[0])
        axR = fig.add_subplot(inner[1], sharey=axL)
        ax2 = fig.add_subplot(outer[2])
        extra = " (with transport)" if trans is not None else ""
        ax0.loglog(_positive(src), p_mbar, "b-", lw=2.5, label="Total source" + extra)
        ax0.loglog(_positive(snk), p_mbar, "r--", lw=2.5, label="Total sink" + extra)
        ax0.set_xlabel("Rate [molecules cm$^{-3}$ s$^{-1}$]", fontsize=12)
        ax0.set_ylabel("Pressure [mbar]", fontsize=12)
        ax0.invert_yaxis()
        ax0.legend(fontsize=11)
        ax0.set_title("budget", fontsize=12)
        top = list(order[:10])
        if trans is not None and rate.shape[1] - 1 not in top:
            top.append(rate.shape[1] - 1)                                    # always show transport
        turnover = np.maximum(0.5 * (src + snk), 1e-300)
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"][:10] + ["k"]        # transport (11th) is black
        names = [f"{labels[i]}   {column[i]:+.1e}" for i in top]
        # absolute rates: loss on the left, production on the right, same logarithmic range on both sides
        vmax = np.abs(rate[:, top]).max()
        hi, lo = 10 ** np.ceil(np.log10(vmax)), 10 ** (np.floor(np.log10(vmax)) - 15)
        for k, i in enumerate(top):
            col = colors[k % len(colors)]
            ls = ":" if labels[i].startswith("transport") else "-"
            axR.plot(_positive(np.clip(rate[:, i], 0, None)), p_mbar, lw=1.8, color=col, ls=ls)
            axL.plot(_positive(np.clip(-rate[:, i], 0, None)), p_mbar, lw=1.8, color=col, ls=ls)
        for ax, side in ((axL, "loss"), (axR, "production")):
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(side, fontsize=12)
        axL.set_xlim(hi, lo)                        # loss grows to the left
        axR.set_xlim(lo, hi)
        axL.invert_yaxis()
        axR.tick_params(labelleft=False)
        axL.set_xlabel("|Rate| [molecules cm$^{-3}$ s$^{-1}$]", fontsize=12)
        axL.xaxis.set_label_coords(1.0, -0.09)
        axL.text(1.0, 1.09, "10 largest reactions: absolute rate", ha="center", fontsize=12, transform=axL.transAxes)
        for k, i in enumerate(top):
            ax2.plot(rate[:, i] / turnover, p_mbar, lw=1.8, color=colors[k % len(colors)], label=names[k],
                     ls=":" if labels[i].startswith("transport") else "-")
        ax2.set_xlim(-1.05, 1.05)
        ax2.axvline(0, color="gray", lw=0.8)
        ax2.set_xlabel("Rate / mean(source, sink)", fontsize=12)
        ax2.set_title("share of the local turnover", fontsize=12)
        ax2.legend(fontsize=9, loc="center left", bbox_to_anchor=(1.02, 0.5),
                   title="reaction   column rate [cm$^{-2}$ s$^{-1}$]", title_fontsize=9)
        ax2.set_yscale("log")
        ax2.invert_yaxis()
        for a in (ax0, axL, axR, ax2):
            a.tick_params(labelsize=10, which="both")
        self._save(fig, f"rates_{self._name(std)}", f"{tag} - {self._name(std)}", tight=False)

    def _rate_table(self, std, labels, column, n=10, with_transport=False):
        """``rates_<species>.txt``: the ``n`` largest producing and consuming reactions (column rates)."""
        prod = [i for i in np.argsort(-column) if column[i] > 0][:n]
        loss = [i for i in np.argsort(column) if column[i] < 0][:n]
        tp, tl = column[column > 0].sum(), -column[column < 0].sum()
        with open(self.dir / f"rates_{self._name(std)}.txt", "w") as f:
            f.write(f"# {self._name(std)}: column-integrated reaction rates [cm-2 s-1]\n")
            scope = "chemistry and transport" if with_transport else "chemistry only; transport not included"
            f.write(f"# total production {tp:.3e}   total loss {tl:.3e}   ({scope})\n")
            for title, idx, tot in (("PRODUCTION", prod, tp), ("LOSS", loss, tl)):
                f.write(f"\n{title}\nrank  column rate    share   reaction\n")
                for r, i in enumerate(idx, 1):
                    f.write(f"{r:4d}  {abs(column[i]):.3e}  {abs(column[i]) / tot:6.1%}   {labels[i]}\n")

    def _resolve(self, species):
        s = str(species)
        sp = self.model.species
        for n, st in zip(sp.name, sp.std):
            if n == s:
                return int(st)
        return None

    # ---- driver ---------------------------------------------------------------
    def update(self, xx, J, it, t):
        """Redraw every enabled figure for the density table ``xx`` (nlayer, nsp)."""
        label = self.ref["label"] if self.ref is not None else None
        tag = f"iteration {it}   t = {t:.3e} s" + (f"   (solid: current, dashed: {label})" if label else "")
        for name in GROUPS:
            if self._wanted(name):
                self._profiles(name, xx, tag)
        if self._wanted("minor"):
            self._minor(xx, tag)
        if self._wanted("elements"):
            self._elements(xx, tag)
        if self._wanted("tp_profile"):
            self._tp(tag)
        if self._wanted("evolution") and self.evolution is not None and self.evolution.t:
            self.evolution.plot(self.dir / "evolution.png", f"iteration {it}   t = {t:.3e} s")
        if self._wanted("rates"):
            for s in self.rate_species:
                self._rates(xx, J, tag, s)


def monitor_from_config(model, state=None) -> Monitor:
    """Build a :class:`Monitor` from ``model.cfg.plots``; ``state`` is drawn dashed ("initial") if no file is given."""
    from .io.tables import read_concentration

    cfg = model.cfg
    pc = cfg.plots
    ref = None
    if pc.compare_to:
        cf = read_concentration(cfg.path(pc.compare_to))
        ref = dict(xx=cf.n, P=cf.P, T=cf.T, label="reference")
    elif state is not None:
        ref = dict(xx=model.full_density(state), P=model.atm.pl, T=model.atm.tl, label="initial")
    return Monitor(model, cfg.out_dir, reference=ref, rate_species=pc.rate_species, rate_transport=pc.rate_transport,
                   figures=pc.figures or None)
