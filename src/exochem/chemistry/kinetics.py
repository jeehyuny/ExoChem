"""Chemical source terms and their exact Jacobian (JAX).

The model state is the number density of every species; the solved ("X")
species are updated, "C" species are constants and "F" species are in
photochemical equilibrium.  For one atmospheric layer the net chemical
production of every species is::

    dn/dt = sum_r nu_r * ( kf_r prod(n_reactants) - kr_r prod(n_products) )  +  photolysis

The Jacobian with respect to the solved species is assembled from the mass-action
derivatives (:meth:`Kinetics._make_jacobian`): each reaction only contributes to the few
entries that involve its own reactants and products.  ``jax.jacfwd`` of the source gives
the same matrix but re-evaluates the whole network once per solved species; it is kept as
:meth:`Kinetics.jacobian_autodiff`, the reference the tests compare against.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .network import Network

# NH4SH, NH3, S8 and H2SO4 condensation switch on over a narrow ramp instead of at a point: a quadratic from zero at
# (1 - NH4SH_RAMP) of saturation to the full excess over saturation at (1 + NH4SH_RAMP).  With a sharp switch the
# layer at the cloud base flips on and off and the time step collapses at every flip.
NH4SH_RAMP = 0.01

# Smoothing [cm-3] of the switch between condensing onto droplets and evaporating from them.
WATER_UPTAKE = 1.0      # s-1, relaxation of droplet water to equilibrium (fast against transport)
AEROSOL_EPS = 1.0e2 # cm-3, "epsilon": small width that rounds off the condense/evaporate switch so the solver does not stall


def droplet_exchange(gas, particle, aer):
    """Rate [cm-3 s-1] at which H2SO4 gas goes into droplets (negative: droplets evaporate), and its derivatives with
    respect to the gas and the particle density (particle = H2SO4 molecules held in droplets).

    ``aer`` = (saturation density, rate per particle cm-3, molecules per particle, seed number, rain-out rate).  The
    driving term is the excess over saturation, limited on the evaporating side by what the droplets hold; the rate
    grows with the number of droplets.
    """
    saturation, per_number, per_particle, seeds = aer[0], aer[1], aer[2], aer[3]
    d = gas - saturation
    total, difference = d + particle, d - particle
    # The smoothing width squared is at most 4 saturation particle, so that nothing can condense when there is no gas,
    # however few molecules there are (a fixed width did, and stalled thin upper atmospheres).
    u = 4.0 * saturation * particle
    width2 = AEROSOL_EPS**2 * u / (AEROSOL_EPS**2 + u)
    slope2 = AEROSOL_EPS**4 * 4.0 * saturation / (AEROSOL_EPS**2 + u) ** 2          # d(width2) / d(particle)
    root = jnp.sqrt(total**2 + width2 + 1e-60)                                      # never exactly zero
    # 0.5 (difference + root), written so that it does not cancel when the gas is far below saturation
    drive = 0.5 * jnp.where(difference >= 0, difference + root,
                            (4.0 * d * particle + width2) / jnp.where(difference >= 0, 1.0, root - difference))
    number = jnp.sqrt((particle / per_particle) ** 2 + seeds**2)
    rate = per_number * number
    q = total / root
    d_gas = rate * 0.5 * (1.0 + q)
    d_particle = rate * 0.5 * (q + 0.5 * slope2 / root - 1.0) + per_number * particle / per_particle**2 / number * drive
    return rate * drive, d_gas, d_particle


def nh4sh_excess(n1, n2, ksp):
    """Supersaturation of NH4SH, ``n1 n2 - ksp`` with a smoothed switch, and its slope with respect to ``n1 n2``.

    ``ksp = inf`` (no condensation) gives zero.
    """
    on = jnp.isfinite(ksp)
    k = jnp.where(on, ksp, 1.0)
    w = jnp.maximum(NH4SH_RAMP * k, 1e-300)
    e = n1 * n2 - k
    value = jnp.where(e >= w, e, jnp.where(e > -w, (e + w) ** 2 / (4.0 * w), 0.0))
    slope = jnp.where(e >= w, 1.0, jnp.where(e > -w, (e + w) / (2.0 * w), 0.0))
    return jnp.where(on, value, 0.0), jnp.where(on, slope, 0.0)


@dataclass
class Layout:
    """Where each species class lives in the full ``(nlayer, nsp)`` state."""
    nsp: int
    xcols: np.ndarray       # solved species columns (X and A)
    ccols: np.ndarray       # constant species
    fcols: np.ndarray       # photochemical-equilibrium species
    water_x: int            # position of H2O within xcols, or -1
    nh3_x: int = -1         # positions of NH3 and H2S within xcols (NH4SH condensation)
    h2s_x: int = -1
    acid_x: int = -1        # positions of H2SO4 gas and of its droplets within xcols
    droplet_x: int = -1
    dwater_x: int = -1


class Kinetics:
    def __init__(self, net: Network, layout: Layout):
        self.net, self.lay = net, layout
        self.ksp = None      # (nlayer,) equilibrium n(NH3) n(H2S) over NH4SH; None = no condensation
        self.sat = None      # (nlayer, nx) saturation density [cm-3] of the condensing gases (NH3, S8, H2SO4), inf elsewhere
        self.kfac = None     # (nlayer, nx+1) condensation coefficient over water's, per gas; the last is NH4SH
        self.aerosol = None  # (nlayer, 5) droplet properties, see droplet_exchange; None = no droplets
        nsp = layout.nsp
        self.xcols = jnp.asarray(layout.xcols)
        self.ccols = jnp.asarray(layout.ccols)
        self.fcols = jnp.asarray(layout.fcols)
        self.r = tuple(jnp.asarray(net.react[:, s]) for s in range(3))
        self.p = tuple(jnp.asarray(net.prod[:, s]) for s in range(3))
        self.pr = jnp.asarray(net.p_react)
        self.pp = tuple(jnp.asarray(net.p_prod[:, s]) for s in range(3))
        self.kf = jnp.asarray(net.kf)
        self.kr = jnp.asarray(net.kr)
        self.rain_mask = jnp.asarray(
            np.array([layout.xcols[i] != 6 for i in range(len(layout.xcols))], dtype=float))
        self._local = self._make_local()
        self._local_jacobian = self._make_jacobian()
        # self.aerosol changes during a run, so it goes in as an argument: compiled code would keep its first value
        source, source_and_jacobian = jax.jit(self._source), jax.jit(self._source_and_jacobian)
        # the rates change with the composition too (third bodies)
        self.source = lambda *args: source(*args, self.aerosol, self.kf, self.kr)
        self.source_and_jacobian = lambda *args: source_and_jacobian(*args, self.aerosol, self.kf, self.kr)
        fast = jax.jit(self._fast_equilibrium)
        self.fast_equilibrium = lambda *args: fast(*args, self.kf, self.kr)

    # ------------------------------------------------------------------
    def _full(self, y, c, f):
        nsp = self.lay.nsp
        x = jnp.zeros(nsp + 1).at[self.xcols].set(y).at[self.ccols].set(c)
        x = x.at[self.fcols].set(f)
        return x.at[nsp].set(1.0)             # padding slot (value 1) for missing reactants

    def _rates(self, x, kf, kr):
        rf = kf * x[self.r[0]] * x[self.r[1]] * x[self.r[2]]
        rr = kr * x[self.p[0]] * x[self.p[1]] * x[self.p[2]]
        return rf, rr

    def _make_local(self):
        nsp = self.lay.nsp
        water_x = self.lay.water_x
        water_col = int(self.lay.xcols[water_x]) if water_x >= 0 else -1    # H2O column of the full table

        nh3_x, h2s_x = self.lay.nh3_x, self.lay.h2s_x

        acid_x, droplet_x, dwater_x = self.lay.acid_x, self.lay.droplet_x, self.lay.dwater_x

        def local(y, c, f, kf, kr, J, rain, tcond, nsat, ksp, sat, kfac, aer):
            x = self._full(y, c, f)
            rf, rr = self._rates(x, kf, kr)
            net = rf - rr
            dx = jnp.zeros(nsp + 1)
            for s in range(3):
                dx = dx.at[self.p[s]].add(net).at[self.r[s]].add(-net)
            rj = J * x[self.pr]                       # photolysis
            dx = dx.at[self.pr].add(-rj)
            for s in range(3):
                dx = dx.at[self.pp[s]].add(rj)
            dy = dx[self.xcols]
            xw = x[water_col] if water_col >= 0 else 0.0                    # H2O density
            dy = dy - y * rain[self.xcols] * xw * self.rain_mask
            if water_x >= 0:                           # H2O condensation sink
                sink = jnp.where(xw > nsat, tcond * (xw - nsat) * xw, 0.0)
                dy = dy.at[water_x].add(-sink)
            dy = dy - tcond * kfac[:-1] * nh4sh_excess(y, 1.0, sat)[0] * y       # pure condensates: the form of the H2O sink
            if nh3_x >= 0 and h2s_x >= 0:              # NH4SH condensation: the same sink for both
                sink = tcond * kfac[-1] * nh4sh_excess(y[nh3_x], y[h2s_x], ksp)[0]
                dy = dy.at[nh3_x].add(-sink).at[h2s_x].add(-sink)
            if droplet_x >= 0:                        # H2SO4 gas <-> droplets; droplets rain out
                into = droplet_exchange(y[acid_x], y[droplet_x], aer)[0]
                dy = dy.at[acid_x].add(-into).at[droplet_x].add(into - aer[4] * y[droplet_x])
            if dwater_x >= 0:                         # water vapor <-> water in the droplets
                h = jnp.maximum(aer[5] + aer[6] * (y[water_x] - aer[7]), 0.0)
                up = WATER_UPTAKE * (y[droplet_x] * h - y[dwater_x])
                dy = dy.at[water_x].add(-up).at[dwater_x].add(up - aer[4] * y[dwater_x])
            return dy

        return local

    def _make_jacobian(self):
        """``d(local)/dy`` of one layer, written out term by term (same equations as :meth:`_make_local`)."""
        nsp = self.lay.nsp
        nx = len(self.lay.xcols)
        water_x = self.lay.water_x
        water_col = int(self.lay.xcols[water_x]) if water_x >= 0 else -1

        # Matrix column (= row) of every species; everything that is not solved, and the padding
        # slot, goes to the extra index nx, which is cut off at the end.
        col = np.full(nsp + 1, nx)
        col[np.asarray(self.lay.xcols)] = np.arange(nx)
        react, prod = np.asarray(self.net.react), np.asarray(self.net.prod)
        p_react, p_prod = np.asarray(self.net.p_react), np.asarray(self.net.p_prod)

        # Thermal: (rf - rr) of a reaction depends on its 6 slots and changes the same 6 species
        # (+ for the products, - for the reactants).  Flat positions in the (nx+1, nx+1) matrix:
        variables = np.concatenate([react, prod], axis=1)
        targets = np.concatenate([prod, react], axis=1)
        where = jnp.asarray((col[targets][:, :, None] * (nx + 1) + col[variables][:, None, :]).reshape(-1))
        sign = jnp.asarray([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])
        # Photolysis: J x[reactant] depends on the reactant alone
        p_targets = np.concatenate([p_react[:, None], p_prod], axis=1)
        p_where = jnp.asarray((col[p_targets] * (nx + 1) + col[p_react][:, None]).reshape(-1))
        p_sign = jnp.asarray([-1.0, 1.0, 1.0, 1.0])
        diag = jnp.arange(nx)

        nh3_x, h2s_x = self.lay.nh3_x, self.lay.h2s_x

        acid_x, droplet_x, dwater_x = self.lay.acid_x, self.lay.droplet_x, self.lay.dwater_x

        def jacobian(y, c, f, kf, kr, J, rain, tcond, nsat, ksp, sat, kfac, aer):
            x = self._full(y, c, f)
            a = [x[self.r[s]] for s in range(3)]
            b = [x[self.p[s]] for s in range(3)]
            d = jnp.stack([kf * a[1] * a[2], kf * a[0] * a[2], kf * a[0] * a[1],            # d(rf - rr)/dv
                           -kr * b[1] * b[2], -kr * b[0] * b[2], -kr * b[0] * b[1]], axis=1)
            jac = jnp.zeros((nx + 1) * (nx + 1))
            jac = jac.at[where].add((sign[None, :, None] * d[:, None, :]).reshape(-1))
            jac = jac.at[p_where].add((p_sign[None, :] * J[:, None]).reshape(-1))
            jac = jac.reshape(nx + 1, nx + 1)[:nx, :nx]
            # rain-out:  -y rain x_water
            xw = x[water_col] if water_col >= 0 else 0.0
            loss = rain[self.xcols] * self.rain_mask
            jac = jac.at[diag, diag].add(-loss * xw)
            if water_x >= 0:
                jac = jac.at[:, water_x].add(-y * loss)
                # condensation:  -tcond (x_water - nsat) x_water, only when supersaturated
                jac = jac.at[water_x, water_x].add(-jnp.where(xw > nsat, tcond * (2.0 * xw - nsat), 0.0))
            value, slope = nh4sh_excess(y, 1.0, sat)
            jac = jac.at[diag, diag].add(-tcond * kfac[:-1] * (slope * y + value))
            if nh3_x >= 0 and h2s_x >= 0:
                on = tcond * kfac[-1] * nh4sh_excess(y[nh3_x], y[h2s_x], ksp)[1]
                for row in (nh3_x, h2s_x):
                    jac = jac.at[row, nh3_x].add(-on * y[h2s_x]).at[row, h2s_x].add(-on * y[nh3_x])
            if droplet_x >= 0:
                _, d_gas, d_drop = droplet_exchange(y[acid_x], y[droplet_x], aer)
                jac = jac.at[acid_x, acid_x].add(-d_gas).at[acid_x, droplet_x].add(-d_drop)
                jac = jac.at[droplet_x, acid_x].add(d_gas).at[droplet_x, droplet_x].add(d_drop - aer[4])
            if dwater_x >= 0:
                h = aer[5] + aer[6] * (y[water_x] - aer[7])
                d_np = WATER_UPTAKE * jnp.maximum(h, 0.0)
                d_nw = jnp.where(h > 0, WATER_UPTAKE * y[droplet_x] * aer[6], 0.0)
                jac = jac.at[water_x, droplet_x].add(-d_np).at[water_x, water_x].add(-d_nw)
                jac = jac.at[water_x, dwater_x].add(WATER_UPTAKE)
                jac = jac.at[dwater_x, droplet_x].add(d_np).at[dwater_x, water_x].add(d_nw)
                jac = jac.at[dwater_x, dwater_x].add(-WATER_UPTAKE - aer[4])
            return jac

        return jacobian

    def set_rates(self, kf, kr) -> None:
        self.kf, self.kr = jnp.asarray(kf), jnp.asarray(kr)

    def _args(self, y, c, f, J, rain, tcond, nsat, aerosol=None, kf=None, kr=None):
        ksp = jnp.full(y.shape[0], jnp.inf) if self.ksp is None else self.ksp
        sat = jnp.full(y.shape, jnp.inf) if self.sat is None else self.sat
        kfac = jnp.ones((y.shape[0], y.shape[1] + 1)) if self.kfac is None else self.kfac
        aerosol = self.aerosol if aerosol is None else aerosol
        aer = jnp.ones((y.shape[0], 8)) if aerosol is None else aerosol
        kf = self.kf if kf is None else kf
        kr = self.kr if kr is None else kr
        return (y, c, f, kf, kr, J, rain, tcond, nsat, ksp, sat, kfac, aer)

    def _source(self, y, c, f, J, rain, tcond, nsat, aerosol=None, kf=None, kr=None):
        return jax.vmap(self._local)(*self._args(y, c, f, J, rain, tcond, nsat, aerosol, kf, kr))

    def _source_and_jacobian(self, y, c, f, J, rain, tcond, nsat, aerosol=None, kf=None, kr=None):
        args = self._args(y, c, f, J, rain, tcond, nsat, aerosol, kf, kr)
        s = jax.vmap(self._local)(*args)
        jac = jax.vmap(self._local_jacobian)(*args)
        return s, jac

    def jacobian_autodiff(self, y, c, f, J, rain, tcond, nsat):
        """The same Jacobian by forward-mode automatic differentiation (slow; used to test it)."""
        return jax.vmap(jax.jacfwd(self._local, argnums=0))(*self._args(y, c, f, J, rain, tcond, nsat))

    # ------------------------------------------------------------------
    def _fast_equilibrium(self, y, c, f, J, kf, kr):
        """n_F = P_F / L_F for the photochemical-equilibrium species (per layer)."""
        nsp = self.lay.nsp

        def one(y, c, f, kf, kr, J):
            x = self._full(y, c, f)
            rf, rr = self._rates(x, kf, kr)
            P = jnp.zeros(nsp + 1)
            L = jnp.zeros(nsp + 1)
            for s in range(3):
                P = P.at[self.p[s]].add(rf).at[self.r[s]].add(rr)
            rj = J * x[self.pr]
            for s in range(3):
                P = P.at[self.pp[s]].add(rj)
            L = L.at[self.pr].add(J)
            # loss frequency: rate / n_species, written without dividing
            rs = [x[self.r[s]] for s in range(3)]
            ps = [x[self.p[s]] for s in range(3)]
            for s in range(3):
                o = [t for t in range(3) if t != s]
                L = L.at[self.r[s]].add(kf * rs[o[0]] * rs[o[1]])
                L = L.at[self.p[s]].add(kr * ps[o[0]] * ps[o[1]])
            return (P / (L + 1e-24))[self.fcols]

        return jax.vmap(one)(y, c, f, kf, kr, J)
