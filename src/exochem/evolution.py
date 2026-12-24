"""Time evolution of selected species during a run.

Every ``evolution.every`` iterations the column density [cm-2] of each chosen species is recorded as

* the total column (the whole atmosphere), and
* the column above each pressure in ``evolution.pressure_pa`` (the part of the column from the
  top of the atmosphere down to that pressure, interpolated in log pressure).

The record is written to ``<out_dir>/Evolution.dat`` and drawn in ``<out_dir>/plots/evolution.png``
(one panel per quantity, one line per species, time on a logarithmic axis).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


class Recorder:
    def __init__(self, model, species, pressures_pa=()):
        self.model = model
        sp = model.species
        by_name = {n: int(s) for n, s in zip(sp.name, sp.std)}
        self.names, self.std = [], []
        for s in species:
            std = by_name.get(str(s))
            if std is None:
                raise KeyError(f"evolution.species: unknown species '{s}'")
            self.names.append(str(s))
            self.std.append(std)
        self.pressures = [float(p) for p in pressures_pa]
        atm = model.atm
        order = np.argsort(np.log10(atm.pl))                         # np.interp needs ascending x
        self._logp, self._order = np.log10(atm.pl)[order], order
        self.t, self.it = [], []
        self.column = []                                              # (n_species,) per record
        self.level = []                                               # (n_pressures, n_species) per record

    def record(self, iteration, t, xx):
        """``xx``: densities on the standard table, shape (nlayer, nsp)."""
        thick = self.model.atm.thickl                                 # layer thickness [cm]
        n = xx[:, [s - 1 for s in self.std]] * thick                  # column density per layer [cm-2]
        self.t.append(t)
        self.it.append(iteration)
        self.column.append(n.sum(axis=0))
        # layers are ordered from the bottom (high P) up; accumulate from the top down
        above = np.cumsum(n[::-1], axis=0)[::-1][self._order]         # column above each layer centre
        self.level.append(np.array([[np.interp(np.log10(p), self._logp, above[:, j]) for j in range(above.shape[1])]
                                    for p in self.pressures]).reshape(len(self.pressures), len(self.std)))

    # ------------------------------------------------------------------
    def write(self, path):
        cols = ["iteration", "time[s]"] + [f"N_total_{n}" for n in self.names]
        for p in self.pressures:
            cols += [f"N_above_{p:g}Pa_{n}" for n in self.names]
        with open(path, "w") as f:
            f.write("# column densities [cm-2]: whole atmosphere, then the column above each listed pressure\n")
            f.write("\t".join(cols) + "\n")
            for it, t, c, l in zip(self.it, self.t, self.column, self.level):
                row = [f"{it:d}", f"{t:.6e}"] + [f"{v:.6e}" for v in c] + [f"{v:.6e}" for v in np.ravel(l)]
                f.write("\t".join(row) + "\n")

    def plot(self, path, title=""):
        import matplotlib.pyplot as plt

        panels = [("total column", [c for c in self.column])] + [
            (f"column above {p:g} Pa", [l[k] for l in self.level]) for k, p in enumerate(self.pressures)]
        t = np.array(self.t)
        keep = t > 0                                                  # the t = 0 start cannot be drawn on a log axis
        fig, axs = plt.subplots(1, len(panels), figsize=(5.2 * len(panels) + 1.5, 5), squeeze=False)
        for ax, (name, series) in zip(axs[0], panels):
            y = np.array(series)
            for j, nm in enumerate(self.names):
                v = np.where(y[:, j] > 0, y[:, j], np.nan)
                ax.plot(t[keep], v[keep], lw=2.2, label=nm)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("Time [s]", fontsize=12)
            ax.set_title(name, fontsize=12)
            ax.tick_params(labelsize=10, which="both")
        axs[0][0].set_ylabel("Column density [cm$^{-2}$]", fontsize=12)
        axs[0][-1].legend(fontsize=10, loc="center left", bbox_to_anchor=(1.02, 0.5))
        fig.suptitle(title, fontsize=11)
        fig.tight_layout()
        fig.savefig(path, dpi=self.model.cfg.plots.dpi)
        plt.close(fig)
