# Examples

Run from the repository root. Each folder holds the inputs of one case; the results are written into the same folder.

    exochem run examples/Earth/earth.yaml

The `Library/` folder (cross sections, opacities and stellar spectra) is needed and is not part of the repository.

| Folder | Starts from | Inputs |
|---|---|---|
| `Jupiter` | chemical equilibrium | `jupiter.yaml`, `atom.dat`, `tp.dat`, `Kzz.dat` |
| `Earth` | mixing ratios in `Species.dat` | `earth.yaml`, `Species.dat`, `tp.dat`, `Kzz.dat` |
| `Venus` | mixing ratios in `Species.dat` | `venus.yaml`, `Species.dat`, `tp.dat`, `Kzz.dat` |
| `TOI-270d` | chemical equilibrium | `toi270d.yaml`, `atom.dat`, `tp.dat` (constant Kzz) |
| `TOI-6894b` | chemical equilibrium | `toi6894b.yaml`, `atom.dat`, `tp.dat` (constant Kzz) |

`atom.dat` holds the elemental abundances and `tp.dat` the height, log10 pressure [Pa] and temperature [K].
