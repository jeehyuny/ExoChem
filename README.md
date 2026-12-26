# ExoChem

One-dimensional photochemical kinetics and vertical transport for planetary atmospheres, with built-in
sensitivity (adjoint) analysis and reaction-pathway tracing.  Differentiable (JAX).

Author: Jeehyun Yang.  ExoChem builds on the model of EPACRIS, which grew out of MEAC, the C code created by Renyu Hu
(Hu, Seager & Bains 2012); it is a new implementation with a different structure and new capabilities: it takes an
RMG-generated chemical network as it is, screens and corrects unphysical rate coefficients automatically, and runs
sensitivity and pathway analysis automatically.  See [PROVENANCE.md](PROVENANCE.md) for the lineage.

Copyright (C) 2026 Jeehyun Yang.  Licence: GNU General Public License v3.0 ([LICENSE](LICENSE)).

**New here? Read the [guide](docs/guide.md):** one page from installation to results.

## How a model is defined

A model is built from three kinds of files, and nothing else is hand-numbered:

| Source | What it gives | Priority |
|---|---|---|
| RMG-generated Cantera YAML + its species adjacency lists | thermal reactions and NASA thermodynamics | first |
| Manual YAML + adjacency lists | reactions and species RMG did not generate | second |
| Photolysis files (`reaction/photolysis/`) | photolysis reactions, adjacency lists, NASA thermodynamics for species the YAMLs lack | thermo only as a fallback |

Species are identified by their **molecular graph** (RMG adjacency list), so isomers are never confused, and are
referred to by **name**.  The species list is written for you at the start of every run
(`<out_dir>/Species.dat`): every species of the three sources, all solved, with the lower boundary held at
thermochemical equilibrium.  Reactions are labelled by their source and position in it: `rmg-490`,
`manual-18`, `photolysis-7`.

Reactions that exceed the gas-kinetic collision limit are corrected by default (`chemistry.collision_limit`);
`exochem check-collisions` reports them.  The mechanism details are in
[the guide](docs/guide.md).

## Installation

```bash
git clone https://github.com/jeehyuny/exochem.git && cd exochem
conda env create -f environment.yml      # creates the environment "exochem" (Python 3.11, JAX, NumPy, SciPy, matplotlib)
conda activate exochem
```

The environment installs exochem itself, so the `exochem` command is available once it is active.  Without
activating, `~/miniforge3/envs/exochem/bin/exochem ...` works as well.  Spectra (`exochem spectrum`) need
[PLATON](https://github.com/ideasrule/platon) installed separately; point `spectrum.platon_python` at its Python.

## Quick start

```bash
exochem write-config my_planet.yaml     # every setting, commented, with its default
exochem check my_planet.yaml            # load everything and report what would be run
exochem run my_planet.yaml              # simulate; figures and tables go to out_dir
exochem sensitivity my_planet.yaml      # which reactions control a species (adjoint analysis)
exochem pathways my_planet.yaml         # trace where a species comes from
```

## Development

```bash
python -m pytest -q tests      # in the activated environment (installed with environment.yml)
```

## Data

The repository contains the code, the documentation, the tests, the example mechanism of Yang et al. (2026) (`reaction/`:
an RMG-generated YAML in `reaction/RMG/` and a manual YAML in `reaction/manual/`, with their species and transport files;
replace the files in these two folders to use another mechanism), the photolysis reactions with their species
and thermodynamic data (`reaction/photolysis/`) and example configurations
(`examples/`).  It does **not** contain the `Library/` folder with the photolysis cross sections, gas opacities,
collision-induced-absorption tables, Henry's-law constants and stellar spectra (1.4 GB).  Put that folder next to `src/` and set `paths.data_root` in your
configuration to the repository folder.  Tests that need it are skipped when it is missing.

Results are written to `paths.out_dir`.  Set it to a folder **outside** the repository (the examples use
`/path/to/exochem_results/<planet>/`); write an absolute path, `~` is not expanded.

## Acknowledgements

ExoChem builds on the model of EPACRIS (Yang & Hu 2024, ApJ 966, 189), which grew out of MEAC, the
photochemical model created by Renyu Hu (Hu, Seager & Bains 2012, ApJ 761, 166).
