> **Superseded.** This page was written for an independent (clean-room) rewrite that was dropped: ExoChem is a derivative of EPACRIS-py (see [PROVENANCE.md](../../PROVENANCE.md)). It is kept only as an outline; its equations are unverified (`TODO[cite]`). Current design: [02-mechanism-yaml.md](02-mechanism-yaml.md).

# Governing equations for the planetary-atmosphere module (draft)

Status: **draft written from general textbook knowledge. Every equation must be checked against a primary source and
cited before it is implemented.** Entries marked `TODO[cite]` have no verified citation yet.

## Continuity equation

For species i with number density n_i(z, t) at altitude z:

    dn_i/dt = P_i - L_i - d(Phi_i)/dz

where P_i and L_i are the chemical production and loss rates per unit volume and Phi_i is the vertical flux.
This is the standard form of one-dimensional photochemical models; Hu, Seager & Bains (2012) describe their model
this way and note that the steady-state form leads to nonlinear algebraic equations and a numerically stiff system
(chemical timescales differ by many orders of magnitude). Reference: Hu, Seager & Bains (2012), ApJ 761, 166, doi:10.1088/0004-637X/761/2/166 (not yet read in full; confirm the equation and notation against the
paper's methods section, and add one or two independent textbook sources).

In the core/module split, P_i and L_i belong to the core (they depend only on the reaction network and the local
state), and the flux term belongs to the planetary-atmosphere module.

## Vertical flux

The flux has an eddy-diffusion part and a molecular-diffusion part, so the continuity equation reads

    dn_i/dt = P_i - L_i - d/dz ( Phi_i^eddy + Phi_i^mol )

In a hydrostatic atmosphere with f_i = n_i / N the mixing ratio and N the total number density:

    Phi_i^eddy = - N K_zz df_i/dz

    Phi_i^mol  = - N D_i [ df_i/dz + f_i ( 1/H_i - 1/H_0 + alpha_i dlnT/dz ) ]

with K_zz the eddy diffusion coefficient, D_i the molecular diffusion coefficient of i in the background gas,
H_i = k T / (m_i g) the scale height of species i, H_0 = k T / (mmw g) the mean scale height (mmw = mean molecular
weight), and alpha_i the thermal-diffusion factor. The bracket in the molecular term has three pieces: ordinary
diffusion down the mixing-ratio gradient, gravitational separation (species heavier than the mean gas sink relative to
it, lighter species rise), and thermal diffusion along the temperature gradient. Because mmw enters through H_0 and
through D_i, the molecular term responds when the mean molecular weight of the atmosphere changes.

### Molecular diffusion in the code

Implemented in `molecular_diffusion` in [atmosphere.py](../../src/exochem/physics/atmosphere.py), evaluated at the upper
edge of each layer and combined with K_zz in `build_transport` in
[transport.py](../../src/exochem/physics/transport.py):

* **Most species:** N D_i = 1.52e18 sqrt(T) sqrt(1/m_i + 1/mmw) [cm-1 s-1], with m_i and mmw in AMU, and alpha_i = 0.25.
  This is the usual binary-diffusion form b_i = N D_i for a trace species in a background gas of mean mass mmw.
  TODO[cite]: source of the 1.52e18 prefactor and of alpha = 0.25.
* **H and H2:** N D_i is taken from power laws in T for each bath-gas group (H2-like: H2, He, H; CO2; N2-like: all other
  species, in `_HH2_DIFFUSION`), combined by Blanc's law with the local number fractions of the three groups, and
  alpha_i = 0.38. The code comment attributes the H2-like constants to Hu et al. (2012). TODO[cite]: confirm that
  and find the source of the CO2 and N2-like constants and of alpha = 0.38.
* **Gravitational and thermal terms:** these appear as an advection-like coefficient `dl` that carries
  (mmw - m_i) g and alpha_i dT/dz, discretised first-order upwind as in the C code.
* **Escape:** the diffusion-limited escape frequency at the top of the grid is
  v_esc,i = [DM_i / N_top] * dz * (mmw - m_i) g / (k T), with DM_i the molecular-diffusion coefficient above, N_top
  the number density and T the temperature at the top, and dz the layer thickness (`escape_velocity`). It is positive only for species lighter than the mean gas (m_i < mmw). For heavier species the expression is
  negative, which would turn escape into an artificial source of that species, so it is clipped at zero
  (`np.maximum(v, 0)`): heavier species have no diffusion-limited escape. For H2 the result is multiplied by
  `transport.mdiff_h2_f`. This clipping follows a correction that Nick Wogan (Photochem) pointed out to the
  maintainer for the original C code.
* **Generality of D_i:** the same correction concerned making molecular diffusion apply to every gas species and not
  only to special cases. In ExoChem the general formula above is used for all species except H and H2, which have
  their own bath-gas power laws. TODO: the exact generalised form that Wogan described is not recorded here; add it,
  with its source, once the maintainer has written it down, and compare it with the current formula.

## Boundary conditions

* Bottom: fixed mixing ratio, fixed flux, or deposition velocity per species.
* Top: zero flux, a prescribed flux, or an escape flux. TODO[cite]: the escape formulations to support
  (diffusion-limited, Jeans, or a prescribed rate).

## Photolysis rate

The rate coefficient of a photolysis channel at altitude z is the integral over wavelength of the actinic flux times
the cross section times the quantum yield. The actinic flux comes from the radiative transfer calculation, which is
specified separately (stage 3). TODO[cite].

## Numerical solution (to decide)

Candidates: implicit (backward Euler) time stepping with Newton iterations on the coupled
reaction-diffusion system; direct steady-state Newton with continuation. The Jacobian is block-tridiagonal in
altitude. The choice is the maintainer's; record it, with the reasons, in `docs/spec/02-numerics.md`.

## Tests that follow from this chapter

* Pure diffusion of a passive tracer: compare with the analytic steady state for constant K_zz.
* A single species with first-order chemistry and diffusion: analytic solution of the 1-D linear problem.
* Mass conservation of every element when no boundary fluxes are present.
