# Mechanism input: RMG/Cantera YAML, a manual YAML and photolysis files

Status: implemented and in use ([`chemistry/mechanism.py`](../../src/exochem/chemistry/mechanism.py),
[`assemble.py`](../../src/exochem/chemistry/assemble.py), [`specieslist.py`](../../src/exochem/chemistry/specieslist.py)).

## Why

RMG writes one Cantera-format YAML file that already holds species, NASA thermodynamics and reactions.  A user
generates a mechanism with RMG and points ExoChem at the YAML.  RMG has no photochemistry, so photolysis is
supplied separately, and a second, manual YAML adds species and reactions RMG did not generate.

## Inputs

| What | File | Notes |
|---|---|---|
| Thermal reactions, species thermodynamics | RMG/Cantera YAML + adjacency-list file (`paths.rmg_yaml`, `rmg_species`) | highest priority |
| Extra reactions and species | manual YAML + adjacency lists (`paths.manual_yaml`, `manual_species`) | next priority |
| Photolysis reactions | `photolysis_reactions.dat`, `photolysis_species.txt`, `photolysis_thermo.dat` in `paths.photolysis_dir` | thermo used only for species neither YAML has |
| Collision-limit transport data | Chemkin `tran.dat` for each YAML (`paths.rmg_transport`, `manual_transport`) | needed for the collision-limit treatment |
| Photolysis cross sections and quantum yields | per-species files in `paths.photo_dir` | |
| Gas opacities and CIA | `paths.opacity_dir` | |
| Stellar spectrum, T-P profile, element abundances | `planet.star_spectrum`, `<out_dir>/tp.dat`, `<out_dir>/atom.dat` | |

Species are identified by their molecular graph (RMG adjacency list) and used by **name**; a molecule found in
several sources is one species, named after the first source that has it (RMG, manual, photolysis).  There are
no species numbers: the species list is generated at the start of each run from the three sources, and a
species' place in it is its column in the density table.  The photolysis species use the
same names as their cross-section files in `Library/PhotochemOpa/`.

Photolysis files are keyed by adjacency list as well: `photolysis_reactions.dat` has lines such as
`O2 => O + O(1D)   4 245` (reactants and products by name, then the wavelength window in nm), and the
quantum-yield channel is the order of the reactions of a reactant.

## Supported by the reader

* Reaction types: elementary Arrhenius, `three-body`, `falloff` (Lindemann, Troe), `pressure-dependent-Arrhenius`
  (PLOG, repeated pressures are summed), `Chebyshev`; `duplicate`, `=>` and `<=>`, integer stoichiometric
  coefficients, `(+M)` and explicit `+ M`.
* Thermodynamics: `NASA7` with any number of temperature ranges and an optional `reference-pressure`.
* The file's `units` block (Cantera's SI defaults when absent), pressure and activation-energy strings
  such as `1 atm` or `10 kcal/mol`.
* Anything else raises `NotImplementedError` naming the reaction: surface and sticking reactions, `SRI`,
  chemically-activated, Blowers-Masel, `orders`, falloff with a specific collider (`(+N2)`), NASA9, Shomate.

## Conventions

* Internal units: rate coefficients in cm3 molecule-1 s-1 (order *n*: (cm3/molecule)^(n-1) s-1), activation
  energies in J/mol, pressure in Pa, densities in cm-3.
* Three-body and falloff rates **include the third-body density**: `rate = k * prod(n_explicit_reactants)`.
* Reverse rates from detailed balance: `kr = kf / Kc`, with `Kc = exp(-dG/RT) * (P0/(kB T))^dn`, `P0 = 1e5 Pa`.
  Each species' polynomial is shifted from its own reference pressure (default 1 atm).
* NASA7 at exactly a range boundary uses the lower polynomial; outside the overall range the nearest polynomial
  is extrapolated (same as Cantera).
* **Chebyshev and PLOG rates are held at the edge of their fitted range** (T and P clamped), unlike Cantera,
  which continues the Chebyshev polynomial. An atmosphere can leave the fit range, and polynomial extrapolation
  grows quickly; clamping is the safer choice. Both are checked in the tests.
* YAML is read with YAML 1.2 rules, as Cantera does: a species called `NO` is a string and `1e+08` is a number.

## Validation

`tests/data/cantera_reference.json` holds effective forward and reverse rate coefficients computed by Cantera
3.2.0 for two fixture mechanisms (every supported rate type, a species called `NO`, duplicates, a unimolecular
falloff, an irreversible reaction, two unit systems, two reference pressures) on 25 states of T = 300 to 1900 K,
P = 1e3 to 5e7 Pa and random composition. Forward rates agree to about 1e-14 and reverse rates to about 3e-14
(relative). The tests need no Cantera. The fixture thermodynamics are **synthetic**, so the comparison tests the
code, not any real species. 

## Reverse rates and the collision limit

Reverse rates follow from detailed balance with the species' NASA thermodynamics; reactions that involve an
excited state (O(1D), SO21, SO23) or HNO4, or that are written `=>`, have none.  Rates above the gas-kinetic
collision limit are brought under it by default (`chemistry.collision_limit`); see `exochem check-collisions`.

## Open points

1. **Third-body efficiencies are parsed but not used by the model.** The network precomputes thermal rates
   from the total density.  Using the efficiencies needs rates that depend on the composition (they would be
   evaluated inside the JAX step, so the Jacobian stays exact).  The H2-rich cases are where it matters.
2. **Rainout** (`transport.rain_factor > 0`) needs Henry's-law constants by species name; not supported yet.
3. **Species present in the YAML but not in the species list**: the species list is generated, so this only
   arises with a user-supplied `paths.species_list`; reactions with unknown species are then ignored.
