# ExoChem guide

ExoChem computes the composition of a planetary atmosphere in one dimension (altitude): thermochemistry,
photochemistry and vertical transport, at a temperature-pressure profile that you provide.

**Contents:** [Install](#1-install) · [First run](#2-first-run) · [Commands](#3-commands) · [Inputs](#4-inputs) ·
[Outputs](#5-outputs) · [If a run does not converge](#6-if-a-run-does-not-converge) ·
[How the model works](#7-how-the-model-works) · [Known limitations](#8-known-limitations)

## 1. Install

```bash
git clone https://github.com/jeehyuny/ExoChem.git exochem
cd exochem
conda env create -f environment.yml
conda activate exochem
```

**You also need the `Library/` data folder** (photolysis cross sections, gas opacities and stellar spectra,
about 1.4 GB). It is not part of the repository; contact the author for it, and put it inside the `exochem` folder,
next to `src/`.

## 2. First run

Each model has its own output folder, **outside** the repository. It holds the inputs that describe the atmosphere
and, after the run, the results.

```
my_planet/
    planet.yaml    configuration
    tp.dat         temperature-pressure profile
    atom.dat       elemental abundances
```

**`tp.dat`** has three columns and no header, from the bottom of the atmosphere to the top: height above the bottom
[km], log10 of the pressure [Pa], and temperature [K]. The rows are the layer edges, so 101 rows give 100 layers.

```
0.000000     7.599883   2150.00
76.323021    7.573984   2113.47
```

**`atom.dat`** has one line per element: a counter, the element symbol, and its abundance by number. Elements you
leave out are treated as absent. Only the first 23 lines are read.

```
0  H   0.920205
1  He  0.077263
2  C   0.000815
3  N   0.000195
4  O   0.001483
5  S   0.000039
```

**`planet.yaml`**, a minimal example. Replace both `/path/to/...` entries with full paths (`~` is not expanded).

```yaml
name: my-planet
planet:
  mass_kg: 3.189048e+26
  radius_m: 61034180.0                  # radius at the bottom of the model
  t_eq: 427.0                           # or insolation, or orbit_au
  star_spectrum: Library/Star/gj876.txt
paths:
  data_root: /path/to/exochem/
  rmg_yaml: reaction/RMG/Yang_and_Hu_2024_Network.yaml
  rmg_species: reaction/RMG/Yang_and_Hu_2024_Species.txt
  manual_yaml: reaction/manual/manual.yaml
  manual_species: reaction/manual/manual_species.txt
  rmg_transport: reaction/RMG/tran.dat
  manual_transport: reaction/manual/manual_tran.dat
  out_dir: /path/to/my_planet/
```

Then:

```bash
exochem check planet.yaml    # load everything and report what would be run
exochem run planet.yaml      # solve to steady state
```

`exochem write-config full.yaml` writes a configuration with **every** setting, its default and an explanation.
The folder `examples/` has complete inputs for Jupiter, Earth, Venus, TOI-270 d and TOI-6894 b; see [examples/README.md](../examples/README.md).

## 3. Commands

Every command takes the configuration file. `exochem <command> --help` lists its options.

| Command | What it does |
|---|---|
| `run` | Solves the model to steady state and draws the figures |
| `check` | Loads the model and prints its size, orbit, and temperature and pressure range |
| `plots` | Redraws the figures from a saved result |
| `sensitivity` | Finds the reactions that control one species at one pressure |
| `pathways` | Traces which reactions form a species |
| `spectrum` | Calculates transmission or emission spectra with [PLATON](https://github.com/ideasrule/platon) |
| `tp` | Writes `tp.dat` from a PICASO temperature-pressure profile |
| `check-collisions` | Lists rate coefficients that exceed the collision limit |
| `structures` | Draws every species into a PDF |
| `write-config` | Writes a commented configuration file |
| `export-species` | Writes the adjacency lists of the species (used to make transport files) |

**Sensitivity** reports `S = d ln X / d ln k`, the relative change of the mixing ratio X for a relative change of a
rate coefficient k. A quick adjoint estimate shortlists reactions (`candidates`), and each is then re-run with k
multiplied by a factor (default 0.1) and ranked by the result. That includes all feedbacks but takes one model run
per reaction, so raise `jobs` to run several at once. Each re-run is saved to `sensitivity/reruns.jsonl` as it
finishes and the progress is printed, so after an interruption the same command continues where it stopped. Delete
that file to run everything again, for example after updating ExoChem. Unfinished reactions are listed in
`sensitivity/pending.txt`. The re-runs are stopped after `max_hours` (default 3, 0 = never), or earlier if the last
one or two take more than half as long again as all the others; those reactions are reported as unfinished.

**Pathways** starts at a species and follows its largest source reactions back through their reactants, giving each
reaction's share and absolute rate, at one pressure or integrated over the column.

**Spectra** need PLATON installed separately; set `spectrum.platon_python` to its Python interpreter, and
`spectrum.star_radius_rsun` and `spectrum.t_star`. A transmission spectrum can be compared with data; see [spectrum.md](spectrum.md) and the
notebook `examples/Transmission_Spectra_Simulator.ipynb`.

## 4. Inputs

### Chemical mechanism

A model is built from three sources. Nothing is numbered by hand.

| Source | Gives | Priority |
|---|---|---|
| RMG-generated Cantera YAML and its adjacency lists (`reaction/RMG/`) | thermal reactions, species thermodynamics | first |
| Manual YAML and its adjacency lists (`reaction/manual/`) | reactions and species that RMG did not generate | second |
| Photolysis files (`reaction/photolysis/`) | photolysis reactions; thermodynamics for species in neither YAML | last |

**To use another mechanism**, replace the files in `reaction/RMG/` and `reaction/manual/` (or point the
configuration elsewhere). RMG's YAML file is used as it is.

UV cross-section files are picked **by structure**: `reaction/photolysis/cross_section_species.txt` gives the
molecule in each file of `paths.photo_dir`, so a mechanism may call it anything (`hcch` uses the `C2H2` file).
When you add a cross-section file, add its adjacency list there.

Species are identified by their **structure** (RMG adjacency list), so isomers are not confused and the same
molecule in two sources is one species. They are referred to by name. Reactions are labelled by source and
position: `rmg-490`, `manual-18`, `photolysis-7`.

Supported reaction types: Arrhenius, three-body, falloff (Lindemann, Troe), pressure-dependent Arrhenius (PLOG) and
Chebyshev. Thermodynamics: NASA7 and NASA9 polynomials. Surface reactions, SRI falloff and other types stop the run
with a message that names the reaction.

Transport files (`tran.dat`, Chemkin format) give the Lennard-Jones parameters for the collision-limit check.

### Species list

At the first run ExoChem writes `Species.dat` into the output folder: every species solved, with the lower boundary
held at chemical equilibrium. **If the file exists it is used as it is**, so you can edit it. Delete it after
changing the mechanism.

| Column | Meaning |
|---|---|
| Name | species name |
| Type | `X` solved, `C` held constant, `F` fast (photochemical equilibrium) |
| Molecular Mass | g/mol |
| Initial Mixing Ratio | used with `imode: 1`, and by `C` species |
| Upper Boundary Flux | upward flux out of the top [cm-2 s-1], in addition to escape |
| Lower Boundary Type | `1` fixed mixing ratio, `2` flux and deposition |
| Dry Deposition Velocity | cm/s |
| Lower Boundary Flux | upward flux into the bottom [cm-2 s-1]; with type `1` and `imode: 1`, the fixed mixing ratio |

### Starting composition (`solver.imode`)

| Value | Start | Needs |
|---|---|---|
| `0` (default) | chemical equilibrium at each layer | `atom.dat` |
| `1` | the initial mixing ratios of the species list, the same at every layer | `Species.dat` |
| `2` | restart from a previous result (`paths.restart_file`, default `Concentration.dat`) | that file |

### Other inputs

* **Stellar spectrum** (`planet.star_spectrum`): two columns, wavelength [nm] and flux at 1 AU [W m-2 nm-1]. The
  flux is scaled to the orbit given by `t_eq`, `insolation` or `orbit_au`.
* **Eddy diffusion:** `transport.kzz` (uniform, cm2/s), or `transport.kzz_file` with two columns, altitude [km] and
  Kzz.
* **PICASO profile:** set `tp_profile.source: picaso`, or run `exochem tp`. The file holds pressure [bar],
  temperature [K] and mean molecular weight [g/mol].

## 5. Outputs

All in the output folder.

| File | Content |
|---|---|
| `Concentration.dat` | height, temperature, pressure and number density [cm-3] of every species, per layer |
| `Concentration_eq.dat` | the chemical-equilibrium starting composition (`imode: 0`) |
| `ChemicalRate.dat`, `ChemicalRate0.dat` | net rate of every reaction in every layer, final and initial [cm-3 s-1] |
| `Photorate.dat` | photolysis rate coefficients at the top layer [s-1] |
| `Evolution.dat` | column densities of the species in `evolution.species` against time |
| `run.log` | a copy of everything the run printed, including warnings and any error (written automatically) |
| `Convergence.dat`, `ConvergenceSpecies.dat` | progress of the solver and the species that limit it; `Convergence.dat` ends with whether the run converged and the wall time |
| `CollisionCorrections.txt` | rate coefficients that were corrected, with a figure |
| `Species_structures.pdf` | the structure of every species |
| `plots/` | mixing-ratio profiles, temperature and Kzz, column evolution, reaction budgets |
| `sensitivity/`, `pathways/` | results of those commands |
| `Spectrum_*.dat`, `Spectrum_report.txt` | spectra, and which species PLATON could include |

## 6. If a run does not converge

* Look at `ConvergenceSpecies.dat` for the species that limit the time step, and where.
* A species that stalls the run can be set to constant (`C`) or fast (`F`) in `Species.dat`.
* Species below a mixing ratio of `solver.minmix` (default `1.0e-15`) do not limit the step or the convergence test,
  so their abundances are not reliable. If a slightly more abundant gas that does not matter stalls the run, raise it
  (for example `1.0e-14`). `minmix: 0` turns it off.
* Continue a run that reached `solver.nmax` with `imode: 2`.

## 7. How the model works

### Continuity equation

For each species with number density n:

```
dn/dt = P - L - d(flux)/dz
```

P and L are chemical production and loss. The flux has an eddy and a molecular part:

```
flux_eddy = - N Kzz df/dz
flux_mol  = - N D [ df/dz + f (1/H - 1/H0 + alpha dlnT/dz) ]
```

N is the total number density, f = n/N the mixing ratio, D the molecular diffusion coefficient, H and H0 the scale
heights of the species and of the mean gas, and alpha the thermal-diffusion factor. Because H0 and D depend on the
mean molecular weight, molecular diffusion follows the composition as it evolves.

* For most species, `N D = 1.52e18 sqrt(T) sqrt(1/m + 1/mmw)` [cm-1 s-1] and alpha = 0.25, with the masses in
  g/mol.
* For H and H2, `N D` comes from power laws in T for three background groups (H2, He, H; CO2; all others),
  combined by Blanc's law, and alpha = 0.38.

### Boundaries

* **Top:** closed. Nothing leaves unless you ask for it: species named in `transport.escape` (e.g. `[H, H2]`)
  escape at the diffusion-limited rate if they are lighter than the mean gas, and any upper boundary flux in the
  species list is added.
* **Bottom:** fixed mixing ratio, or flux and dry deposition, per species.

### Chemistry

Reverse rate coefficients follow from detailed balance with the NASA polynomials. Reactions written `=>`, or
involving O(1D), SO21, SO23 or HNO4, have no reverse.

**Collision limit.** A rate coefficient cannot exceed the rate of collisions. Each layer is tested at its own
temperature and pressure, and a rate with two or more reactants that never exceeds the limit is left as written. One
that does, and does not depend on pressure, is set to the limit in those layers. A pressure-dependent one is, in every
layer, kept at or below the limit and, where it is colder than 1000 K, at or below its value at 1000 K and the same
pressure, so that it still falls with pressure. No rate is raised. The other direction follows from detailed balance. Switch this off with
`chemistry.collision_limit`.

**Condensation.** Water above its saturation density is removed at a rate set by `transport.aerosol_size`
(`transport.saturation_reduction` scales the saturation density). NH3 (as ice or liquid) and S8 (as sulfur) condense
in the same way wherever they exceed their saturation densities, with the narrow ramp described below. NH3 and H2S are
likewise removed as solid NH4SH where their product exceeds its equilibrium value (the sink rises over a narrow ramp,
1% either side of it, which keeps the time step from collapsing). Removed material does not return to the gas; only
H2SO4 in droplets does. Each condensation is on by default and has its own switch: `transport.h2o_condensation`,
`nh3_condensation`, `s8_condensation`, `nh4sh_condensation` and `h2so4_condensation`.

**Sulfuric acid droplets.** When H2SO4 is in the model, ExoChem adds a column `H2SO4aer`, the H2SO4 held in droplets;
nothing has to be added to the species list. Gas above saturation goes into the droplets and the droplets evaporate
where the air is below saturation. In each layer the acid concentration balances the local water vapor, which sets how
much gas is released (activities from Zeleznik 1991), and the exchange rate follows from the number and size of the
droplets. The droplets mix with the gas, fall, and stay where they reach the ground. `transport.h2so4_radius` (default
1e-7 m) sets their size, which matters: large droplets fall fast and drain the sulfur from high altitudes.
`transport.particle_rainout_days` (default 0, no rain) removes them where it can rain: from the ground to the top of
the lowest region in which water is saturated; use about 4 for Earth. Where water never condenses, nothing rains. The
number of seed droplets (5 cm-3) and the droplet density are fixed assumptions. `h2so4_radius: 0` switches the
droplets off, and H2SO4 is then only removed above saturation over 75 wt% acid.

If H2O is in the model, ExoChem also adds `H2SO4aerH2O`, the water dissolved in the same droplets (molecules cm-3, on top
of the one used to make each H2SO4). The droplets stay in balance with the humidity around them: they take this water
from the vapor, carry it down as they fall and give it back where they evaporate. This matters where droplets hold as
much water as the air does, as above the clouds of Venus, and hardly at all on Earth.

### Photolysis

The stellar beam is attenuated by absorption and Rayleigh scattering, and the diffuse light is computed with a
delta-Eddington two-stream method. Photolysis rates are the integral over wavelength of actinic flux times cross
section times quantum yield, and are recomputed as the composition changes.

### Solver

Implicit (backward Euler) time steps whose size adapts to the fastest relative change, with a block-tridiagonal
linear solve in altitude and an analytically assembled chemistry Jacobian. A run has converged when the largest
`|dn/dt| / n`, ignoring the top 8 layers, is below `solver.tol`. The times in `Evolution.dat` are the sums of these
steps: first-order accurate, without error control.

## 8. Known limitations

* **A specific collision partner, such as `(+N2)`, is not handled:** such a reaction currently gets a rate of
  essentially zero.
* **Third-body collision efficiencies are not applied;** the total gas density is used.
* Rainout and aerosols are not supported.
* The temperature profile is fixed during a run.
* Clouds and horizontal transport are not included.
