"""Assembles a complete ExoChem model from a :class:`~exochem.config.Config`."""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from .chemistry.kinetics import Kinetics, Layout
from .chemistry.assemble import assemble, read_species_rows
from .chemistry.network import build_network_assembled, parse_reaction_label
from .config import Config
from .constants import AMU, KBOLTZMANN
from .io import tables
from .physics import atmosphere as A
from .physics.aerosol import SEED_NUMBER, Droplets, droplet_rainout
from .physics.transport import build_transport


@dataclass
class State:
    """Number densities [cm-3], each ``(nlayer, n_class)``."""
    y: np.ndarray   # solved species
    c: np.ndarray   # constant species
    f: np.ndarray   # photochemical-equilibrium species


# Molar mass [g mol-1] and condensed density [kg m-3] of the condensates other than water.  They set each one's
# condensation coefficient, m v / (2 rho d) (Hamill et al. 1977; Toon & Farlow 1981), relative to that of water.
# Densities: NH3 ice at 171 K, Olovsson & Templeton (1959); orthorhombic sulfur, Meyer (1976); NH4SH (listed
# as NH4HS), CRC Handbook of Chemistry and Physics, 95th edition.
CONDENSATE = {"NH3": (17.031, 834.0), "S8": (256.52, 2070.0), "H2SO4": (98.079, 1800.0), "NH4SH": (51.11, 1170.0)}


def condensation_factor(name: str) -> float:
    """k_c of a condensate over k_c of water (mass 18, density 1000): the speed goes as 1 / sqrt(mass)."""
    mass, density = CONDENSATE[name]
    return float(np.sqrt(mass / 18.0) * 1000.0 / density)


DROPLET = "H2SO4aer"      # H2SO4 held in droplets [molecules cm-3]; added by the model, not listed in the species file


DROPLET_WATER = "H2SO4aerH2O"      # water dissolved in the same droplets [molecules cm-3]; added with them


def _add_droplets(sp: tables.SpeciesTable, name: str = DROPLET, mass: float = 98.079) -> None:
    """Append the droplet column to the species table: no chemistry, starts empty, deposits at the ground."""
    sp.name.append(name)
    sp.kind.append("X")
    sp.std = np.append(sp.std, int(sp.std.max()) + 1)
    sp.mass = np.append(sp.mass, mass)
    sp.lower_type = np.append(sp.lower_type, 2)
    for field in ("mix", "upper_flux", "dep_vel", "lower_flux"):
        setattr(sp, field, np.append(getattr(sp, field), 0.0))


class _ScaledPhotolysis:
    """Photolysis calculator whose rate coefficients are multiplied by fixed factors (sensitivity runs)."""

    def __init__(self, photo, scale):
        self._photo, self._scale = photo, np.asarray(scale)

    def __getattr__(self, name):
        return getattr(self._photo, name)

    def rates(self, xx):
        return jnp.asarray(self._photo.rates(xx)) * self._scale[None, :]


class Model:
    def __init__(self, cfg: Config, rate_scale: dict | None = None):
        """``rate_scale`` maps reaction labels (``"G209"``, ``"P52"``) to factors that multiply the rate
        coefficient (forward and reverse together for thermal reactions); used by the sensitivity analysis."""
        self.cfg = cfg
        from .chemistry.specieslist import ensure_species_list
        species_file, graphs = ensure_species_list(cfg)        # written from the mechanism files unless one is given
        self.species = sp = tables.load_species(species_file)
        acid_in_model = any(n == "H2SO4" and k == "X" for n, k in zip(sp.name, sp.kind))
        droplets = (acid_in_model and cfg.transport.h2so4_condensation and cfg.transport.h2so4_radius > 0
                    and DROPLET not in sp.name)
        if droplets:
            _add_droplets(sp)
            if any(n == "H2O" and k == "X" for n, k in zip(sp.name, sp.kind)):
                _add_droplets(sp, DROPLET_WATER, 18.015)
        nsp = int(sp.std.max())
        self.nsp = nsp
        self.atm = atm = A.build_atmosphere(cfg)
        nl = atm.nlayer

        # ---- species bookkeeping ------------------------------------
        ix, ic, iff = sp.select("X"), sp.select("C"), sp.select("F")
        self.ix, self.ic, self.if_ = ix, ic, iff
        self.std_x = sp.std[ix]
        self.names_x = np.array([sp.name[i] for i in ix])
        self.mass_x = sp.mass[ix].astype(float)
        self.nx = len(ix)
        self.fixed = sp.lower_type[ix] == 1
        water_x = int(np.where(self.names_x == "H2O")[0][0]) if (self.names_x == "H2O").any() else -1
        self.layout = Layout(
            nsp=nsp,
            xcols=self.std_x - 1,
            ccols=sp.std[ic] - 1,
            fcols=sp.std[iff] - 1,
            water_x=water_x,
            nh3_x=int(np.where(self.names_x == "NH3")[0][0]) if (self.names_x == "NH3").any() else -1,
            h2s_x=int(np.where(self.names_x == "H2S")[0][0]) if (self.names_x == "H2S").any() else -1,
            acid_x=int(np.where(self.names_x == "H2SO4")[0][0]) if droplets else -1,
            droplet_x=int(np.where(self.names_x == DROPLET)[0][0]) if droplets else -1,
            dwater_x=int(np.where(self.names_x == DROPLET_WATER)[0][0]) if (self.names_x == DROPLET_WATER).any() else -1,
        )

        self.particle_x = [p for p in (self.layout.droplet_x, self.layout.dwater_x) if p >= 0]    # not gas

        # ---- thermodynamics, reactions --------------------------------
        pth = cfg.paths
        if not (pth.rmg_yaml or pth.manual_yaml):
            raise ValueError("no reaction mechanism: set paths.rmg_yaml (and, if you have one, paths.manual_yaml)")
        rows = [r for r in read_species_rows(species_file) if r[0] not in (DROPLET, DROPLET_WATER)]     # no molecular graph
        asm = assemble(rows, cfg.path(pth.rmg_yaml),
                       cfg.path(pth.rmg_species), cfg.path(pth.manual_yaml), cfg.path(pth.manual_species),
                       cfg.path(pth.photolysis_dir), graphs=graphs)
        if asm.report["no thermo"]:
            warnings.warn("no thermodynamic data for " + ", ".join(asm.report["no thermo"])
                          + ": reactions of these species have no reverse rate")
        for w in asm.report["name/graph warnings"]:
            warnings.warn(w)
        self.assembly = asm
        self.photo_table = SimpleNamespace(P=asm.photolysis_table())
        collision = None
        if cfg.chemistry.collision_limit:
            from .collision_check import transport_for
            transport, _ = transport_for(cfg, asm)
            if transport:
                collision = (transport, float(atm.tl.min()), float(atm.tl.max()))
            else:
                warnings.warn("the collision-limit treatment is on but there is no transport data "
                              "(set paths.rmg_transport / manual_transport); rates are used as given")
        self.network = build_network_assembled(asm, atm.tl, atm.pl, atm.MM, nsp,
                                               threebody=cfg.chemistry.threebody, collision=collision)
        if collision is not None:
            n = sum(1 for c in self.network.collision_log if c.case != 3)
            warnings.warn(f"collision limit: {n} reaction directions were brought under the collision rate "
                          "(exochem check-collisions lists them)")
        self.photo_scale = np.ones(self.network.n_photo)
        for label, factor in (rate_scale or {}).items():
            self._scale_reaction(label, float(factor))
        self.kinetics = Kinetics(self.network, self.layout)

        # ---- per-layer auxiliary data ---------------------------------
        if cfg.transport.rain_factor > 0:
            raise NotImplementedError("rainout needs a Henry's-law table keyed by species name, which is not ported; "
                                      "set transport.rain_factor to 0 (or give paths.species_list)")
        self.rain = jnp.asarray(A.rainout_rates(cfg, atm, nsp))
        t = cfg.transport
        mass_amu = AMU
        self.tcond = jnp.asarray(
            9.0 * mass_amu / 1e3 * np.sqrt(8.0 * KBOLTZMANN * atm.tl / np.pi / 18.0 / mass_amu)
            / t.aerosol_size * 1e6)
        self.nsat = jnp.asarray(A.water_saturation(atm, t.saturation_reduction) if t.h2o_condensation
                                else np.full(atm.nlayer, np.inf))
        sat = np.full((atm.nlayer, self.nx), np.inf)          # gases that condense as pure solids or liquids
        for name, on, saturation in (("NH3", t.nh3_condensation, A.ammonia_saturation),
                                     ("S8", t.s8_condensation, A.sulfur_saturation),
                                     ("H2SO4", t.h2so4_condensation, A.sulfuric_acid_saturation)):
            if on:
                sat[:, self.names_x == name] = saturation(atm)[:, None]
        kfac = np.ones((atm.nlayer, self.nx + 1))
        for name in ("NH3", "S8", "H2SO4"):
            kfac[:, :-1][:, self.names_x == name] = condensation_factor(name)
        kfac[:, -1] = condensation_factor("NH4SH")
        self.kinetics.kfac = jnp.asarray(kfac)
        self.droplets = None
        if droplets:
            sat[:, self.layout.acid_x] = np.inf                # H2SO4 goes into droplets instead of being removed
            self.droplets = Droplets(atm.tl, atm.pl, t.h2so4_radius)
            self.settling = self.droplets.settling_velocity(atm.gravity)
        self.kinetics.sat = jnp.asarray(sat)
        if t.nh4sh_condensation:
            self.kinetics.ksp = jnp.asarray(A.nh4sh_saturation(atm))
        self.KE = A.eddy_diffusion(cfg, atm)
        self.J = jnp.zeros((nl, self.network.n_photo))
        self.mmw = None
        self.transport = None

    # ------------------------------------------------------------------
    def full_density(self, st: State) -> np.ndarray:
        """All species on the standard ``(nlayer, nsp)`` table (zeros for species not modelled)."""
        xx = np.zeros((self.atm.nlayer, self.nsp))
        xx[:, self.layout.xcols] = np.asarray(st.y)
        xx[:, self.layout.ccols] = np.asarray(st.c)
        xx[:, self.layout.fcols] = np.asarray(st.f)
        return xx

    def column_names(self) -> list:
        """Name of each column of :meth:`full_density` (the column number where no species sits there)."""
        sp = self.species
        by_std = {int(st): n for n, st in zip(sp.name, sp.std)}
        return [by_std.get(i, str(i)) for i in range(1, self.nsp + 1)]

    def _scale_reaction(self, label: str, factor: float) -> None:
        kind, n = parse_reaction_label(label)
        net = self.network
        if kind == "P":
            hit = np.where(net.p_std == n)[0]
            self.photo_scale[hit] *= factor
        else:
            hit = np.array([i for i, (k, s) in enumerate(zip(net.kind, net.std)) if k == kind and s == n], int)
            net.kf[:, hit] *= factor
            net.kr[:, hit] *= factor
            net.scale[hit] *= factor
        if hit.size == 0:
            raise ValueError(f"reaction {label} is not part of this model's reaction list")

    def photolysis(self, cache_dir=None):
        """Radiative-transfer / photolysis-rate calculator bound to this model."""
        from .physics.radiation import Photolysis
        photo = Photolysis(self.cfg, self.atm, self.species, self.photo_table, self.network.p_std, self.nsp, cache_dir,
                           xs_files=self.assembly.xs_files)
        return _ScaledPhotolysis(photo, self.photo_scale) if np.any(self.photo_scale != 1.0) else photo

    # ------------------------------------------------------------------
    def update_transport(self, st: State) -> None:
        """Rebuild everything that depends on the bulk composition of ``st``.

        That is the mean molecular weight (number-weighted mass of every modelled
        species, helium included), the H/H2 diffusion constants (bath-gas mixture),
        and from them the molecular diffusion, escape and transport matrix.
        """
        sp = self.species
        if self.network.third_bodies:
            self.network.update_third_bodies(self.full_density(st))
            self.kinetics.set_rates(self.network.kf, self.network.kr)
        n = np.concatenate([np.asarray(st.y), np.asarray(st.c), np.asarray(st.f)], axis=1)
        mass = np.concatenate([sp.mass[self.ix], sp.mass[self.ic], sp.mass[self.if_]]).astype(float)
        names = np.array([sp.name[i] for i in (*self.ix, *self.ic, *self.if_)])
        if self.droplets is not None:
            n[:, self.particle_x] = 0.0   # droplets are not part of the gas
        self.mmw = A.mean_molecular_mass(n, mass)
        bath = A.bath_gas_fractions(n, names)
        DM, dl = A.molecular_diffusion(self.cfg, self.atm, self.names_x, self.mass_x, self.mmw, bath)
        self.vesc = A.escape_velocity(self.cfg, self.atm, DM, self.std_x, self.names_x, self.mass_x, self.mmw, self.nsp)
        sp, ix = self.species, self.ix
        vesc = np.array(self.vesc[self.std_x - 1])
        if self.droplets is not None:                          # droplets mix with the gas, fall, and do not escape
            p = self.particle_x
            DM, dl = np.array(DM), np.array(dl)
            DM[:, p] = dl[:, p] = vesc[p] = 0.0
        self.transport = build_transport(
            self.atm, self.KE, DM, dl, vesc,
            sp.dep_vel[ix], sp.upper_flux[ix], sp.lower_flux[ix])
        if self.droplets is not None:
            self._settle()
            self._update_droplets(st)
        T = self.transport
        self._tr = tuple(jnp.asarray(a) for a in (T.lower, T.diag, T.upper, T.source))
        self._fix_idx = jnp.asarray(np.where(self.fixed)[0])

    def _settle(self) -> None:
        """Add gravitational settling of the droplets to the transport matrix (first-order upwind)."""
        v, dz, T = self.settling, self.atm.thickl, self.transport
        for p in self.particle_x:
            T.upper[:-1, p] += v[1:] / dz
            T.diag[:, p] -= v / dz                             # from the lowest layer they fall to the ground

    def _update_droplets(self, st: State) -> None:
        """Acid concentration and saturation of the droplets for the current water vapor."""
        names = self.column_names()
        water = self.full_density(st)[:, names.index("H2O")] if "H2O" in names else np.zeros(self.atm.nlayer)
        saturation, per_particle, self.acid_weight_fraction = self.droplets.state(water)
        rain = droplet_rainout(water, np.asarray(self.nsat), self.cfg.transport.particle_rainout_days)
        # water per H2SO4 in the droplets and its slope with the water vapor
        step = np.maximum(water * 1e-3, 1.0)
        h = self.droplets.water_per_acid(water)
        slope = (self.droplets.water_per_acid(water + step) - h) / step
        self.kinetics.aerosol = jnp.asarray(np.stack(
            [saturation, self.droplets.collision_coefficient(), per_particle,
             np.full(self.atm.nlayer, SEED_NUMBER), rain, h, slope, water], axis=1))

    # ------------------------------------------------------------------
    def _from_species_list(self) -> State:
        """IMODE 1: the 'Initial Mixing Ratio' column of the species list, the same at every layer.

        Species with a fixed lower boundary (lower type 1) start from their boundary mixing
        ratio at the bottom layer, as in the C code.
        """
        sp, MM = self.species, self.atm.MM[:, None]
        y = MM * sp.mix[self.ix][None, :]
        st = State(y=y, c=MM * sp.mix[self.ic][None, :], f=MM * sp.mix[self.if_][None, :])
        self._set_fixed_bottom(st)
        return st

    def _set_fixed_bottom(self, st: State, given_only: bool = False) -> None:
        """Hold each species with a fixed lower boundary at the species list's mixing ratio.

        ``given_only`` (restarts) leaves a species as it is where the list has 0: a run that started from chemical
        equilibrium takes its boundary values from there, not from the list.
        """
        fix = self.fixed
        if given_only:
            fix = fix & (self.species.lower_flux[self.ix] > 0)
        st.y[0, fix] = self.species.lower_flux[self.ix][fix] * self.atm.MM[0]

    # ------------------------------------------------------------------
    def initial_state(self) -> State:
        cfg, atm = self.cfg, self.atm
        imode = cfg.solver.imode
        if imode == 2:
            rf = cfg.path(cfg.paths.restart_file) if cfg.paths.restart_file else cfg.concentration_file
            cf = tables.read_concentration(rf)
            imp_mm = cf.P / KBOLTZMANN / cf.T * 1e-6           # file's own total density
            xx = cf.n / imp_mm[:, None] * atm.MM[:, None]      # rescale mixing ratios to this grid
            if self.droplets is not None and self.nsp - len(self.particle_x) <= xx.shape[1] < self.nsp:     # written without droplets or their water
                xx = np.concatenate([xx, np.zeros((atm.nlayer, self.nsp - xx.shape[1]))], axis=1)
            st = State(y=xx[:, self.layout.xcols], c=xx[:, self.layout.ccols], f=xx[:, self.layout.fcols])
            self._set_fixed_bottom(st, given_only=True)        # the species list wins over the file
        elif imode == 0:
            from .equilibrium import equilibrium_state
            st = equilibrium_state(self)
            if self.droplets is not None:
                st.y[:, self.particle_x] = 0.0
        elif imode == 1:
            st = self._from_species_list()
        else:
            raise ValueError(f"IMODE {imode} not supported (0: equilibrium, 1: species list, 2: restart file)")
        self._warn_if_no_helium(st)
        self.update_transport(st)
        return st

    def _warn_if_no_helium(self, st: State) -> None:
        sp = self.species
        for kind, arr in (("X", st.y), ("C", st.c), ("F", st.f)):
            for j, i in enumerate({"X": self.ix, "C": self.ic, "F": self.if_}[kind]):
                if sp.name[i] == "He" and not np.asarray(arr)[:, j].any():
                    warnings.warn("He is in the species list but its initial abundance is zero everywhere; "
                                  "the model gas will contain no helium (set its initial mixing ratio).")

    # ------------------------------------------------------------------
    def rhs(self, st: State, J=None) -> jnp.ndarray:
        J = self.J if J is None else J
        low, dia, upp, src = self._tr
        y = jnp.asarray(st.y)
        chem = self.kinetics.source(y, jnp.asarray(st.c), jnp.asarray(st.f), J, self.rain, self.tcond, self.nsat)
        return self._apply(chem, y, low, dia, upp, src)

    def _apply(self, chem, y, low, dia, upp, src):
        z = jnp.zeros((1, y.shape[1]))
        prev = jnp.concatenate([z, y[:-1]])
        nxt = jnp.concatenate([y[1:], z])
        f = chem + low * prev + dia * y + upp * nxt + src
        return f.at[0, self._fix_idx].set(0.0)

    def rhs_and_jacobian(self, st: State, J=None):
        """Return ``f`` and the block-tridiagonal Jacobian ``(D, L, U)``."""
        J = self.J if J is None else J
        low, dia, upp, _ = self._tr
        y = jnp.asarray(st.y)
        chem, jac = self.kinetics.source_and_jacobian(
            y, jnp.asarray(st.c), jnp.asarray(st.f), J, self.rain, self.tcond, self.nsat)
        f = self._apply(chem, y, low, dia, upp, self._tr[3])
        D, L, U = self._assemble(jac, low, dia, upp)
        return f, D, L, U

    def _assemble(self, jac, low, dia, upp):
        idx = self._fix_idx
        D = jac + jax.vmap(jnp.diag)(dia)
        # lower-boundary species with fixed mixing ratio are frozen
        D = D.at[0, idx, :].set(0.0).at[0, :, idx].set(0.0)
        upp = upp.at[0, idx].set(0.0)
        low = low.at[1, idx].set(0.0)
        return D, jax.vmap(jnp.diag)(low), jax.vmap(jnp.diag)(upp)
