> **Superseded.** This page was written for an independent (clean-room) rewrite that was dropped: ExoChem is a derivative of EPACRIS-py (see [PROVENANCE.md](../../PROVENANCE.md)). It is kept only as an outline; its equations are unverified (`TODO[cite]`). Current design: [02-mechanism-yaml.md](02-mechanism-yaml.md).

# Scope and architecture

## Version 1

A one-dimensional (altitude) model of a planetary atmosphere at a **prescribed** temperature-pressure profile that
computes the steady-state composition from:

* thermochemical and photochemical kinetics,
* vertical transport by eddy and molecular diffusion,
* escape at the top, deposition and fluxes at the boundaries,
* a stellar spectrum attenuated through the atmosphere for the photolysis rates,

together with the analysis tools: sensitivity analysis (normalized coefficients of any abundance to any rate) and
reaction-pathway tracing.

Out of scope for version 1: climate (temperature calculation), clouds and aerosol microphysics, horizontal transport.

## Architecture: a core and environment modules

The name says planets, but the design should not close the door on other astrochemical settings (disks, cold clouds).
So the code is split in two layers:

* **Core**: species and reaction data model, rate laws, thermodynamics, the kinetic source terms, the nonlinear solver,
  the sensitivity analysis and the pathway tracer. Knows nothing about altitude, gravity or planets.
* **Environment modules**: supply what the core needs for one setting: geometry and transport, radiation field,
  boundary conditions, and the data conventions of that setting. Version 1 has one module, the planetary atmosphere.
  Other settings (disk, cloud core, gas-grain chemistry) would be added as modules without changing the core.

Open question for the maintainer: how general should the core's reaction types be from the start (for example
surface and grain reactions)? Supporting them later may need changes in the core, so decide before stage 1.

## Later versions

Radiative-convective temperature solver, coupling loop with the chemistry, and CO2-removal scenarios for Earth,
Venus and Mars. These are separate research tasks and get their own specifications.

## Stages

| Stage | Content | Validation |
|---|---|---|
| 1 | Core kinetics: data model, rate laws, reverse rates from thermodynamics, 0-D integrator | Cantera as a black box, same mechanism |
| 2 | Planetary-atmosphere module: vertical transport and steady-state solver | analytic diffusion solutions, published model comparisons |
| 3 | Photolysis: stellar spectrum, radiative transfer, cross sections | analytic atmospheres, then published models |
| 4 | Gradients (JAX), sensitivity analysis and pathway tracing | finite differences, and hand-solvable reaction networks |

## Design questions to settle before stage 1 (maintainer decides)

* Input format for species and reactions (own YAML schema, or reading an existing open format).
* Which thermodynamic data format (NASA polynomials are the usual choice; confirm the source and licence).
* Solver strategy for the stiff steady-state problem (implicit time stepping, Newton with continuation, or both).
* Units convention inside the code (SI, or cgs as is common in the field).
