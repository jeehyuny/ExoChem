# Transmission and emission spectra

`exochem` calculates the spectrum of a finished model with [PLATON](https://github.com/ideasrule/platon) and can
compare a transmission spectrum with data, for example from JWST. You can use the notebook
[examples/Transmission_Spectra_Simulator.ipynb](../examples/Transmission_Spectra_Simulator.ipynb) or the command line.

## 1. Install PLATON (once)

PLATON is a separate program (GPL-3.0); exochem only calls it. It needs the `jax_1d` branch, which takes abundances
layer by layer. Give it its own environment:

```bash
conda create -n platon python=3.12
conda activate platon
git clone -b jax_1d https://github.com/ideasrule/platon.git
pip install -e ./platon
```

PLATON downloads its opacity data the first time it runs, which takes a while and needs disk space.

Note the path of this Python (`which python`), for example `~/miniforge3/envs/platon/bin/python`. exochem runs
PLATON with it, so the model and PLATON can stay in separate environments.

## 2. What you need

1. A finished model run: its YAML file, with `Concentration.dat` in the output folder.
2. The stellar radius [solar radii] and effective temperature [K].
3. Optional, for a comparison: a measured transmission spectrum (format below).

## 3. Run it

**Notebook.** Install Jupyter in the exochem environment (`pip install jupyter`), open the notebook, edit the first
code cell, and run all cells.

**Command line.** Add this to the YAML file of the run, then call `exochem spectrum my_planet.yaml`:

```yaml
spectrum:
  star_radius_rsun: 0.38
  t_star: 3506
  platon_python: ~/miniforge3/envs/platon/bin/python
  observation: /path/to/jwst_spectrum.txt   # optional
  fit_haze: true                            # optional
  remove: [H2O, CH4, CO2]                   # optional
```

## 4. Format of the measured spectrum

A text file with a header row, separated by commas, tabs or spaces. Lines starting with `#` are comments (if the file
has no other header row, the last comment line before the data is used). Each row needs:

| What | Recognised column names |
|---|---|
| Wavelength bin | `wavelength` or `wave`, with `wavelength_error` / `half_width` (half) or `full_width`; or `waveMin` and `waveMax` |
| Value | `depth`, `transit_depth`, `rp^2` or `yval` (transit depth); or `rp_rs` / `rp/rs` (radius ratio) |
| Error | `error`, `err` or `depth_err`; or `yerrLow` and `yerrUpp` (the two are averaged) |
| Instrument (optional) | `instrument` or `dataset` |

**No bin widths.** A file with only the wavelength of each point also works: each half width is then half the smaller
gap to the neighboring points (of the same instrument). The line printed by the run says so. Give the widths if you
have them.

**Units.** Wavelengths are in µm, or in nm if the name says so (`wave (nm)`). The unit of a depth is taken from the name
(`depth_ppm`, `depth (%)`) or from `observation_units`. It is never guessed: a depth of 0.29 could be a percentage or a
fraction. The two layouts `wavelength, wavelength_error, rp^2, rp^2_error` (fractions) and
`wave, waveMin, waveMax, yval, yerrLow, yerrUpp` (ppm) need no unit.

**Other column names** are described in the YAML file (in the notebook, `COLUMNS` and `UNITS`):

```yaml
spectrum:
  observation: my_data.txt
  observation_columns: {wavelength: lam, bin_low: lmin, bin_high: lmax, depth: tdepth, error: sig}
  observation_units: ppm
```

The entries are `wavelength`, `half_width`, `full_width`, `bin_low`, `bin_high`, `depth`, `rp_rs`, `error`,
`error_low`, `error_high` and `instrument`.

**Several instruments** (for example NIRISS and NIRSpec): put them in one file with an `instrument` column. Each gets
its own offset. In the figure, the data of the others are moved onto the first instrument's offset, by the amount given
in the legend; the data in `Spectrum_compare.dat` stay as measured.

Every run prints how the file was read (number of points, wavelength and depth range, median error, columns and unit).
Check that line first. The model is calculated in exactly the wavelength bins of the data.

## 5. Settings

| Setting | Meaning | Default |
|---|---|---|
| `kinds` | `transit`, `eclipse` or both | `[transit]` |
| `observation` | Measured transmission spectrum to compare with | none |
| `observation_columns`, `observation_units` | Describe a file whose columns or unit are not recognised (section 4) | none |
| `fit_offset` | For each instrument, shift the model by the mean of (data - model), weighted by 1/error², which gives the smallest chi-square | `true` |
| `fit_haze` | Fit the strength and slope of the haze to the data | `false` |
| `scattering_factor`, `scattering_slope` | Haze if it is not fitted: factor × Rayleigh, cross section ∝ wavelength^-slope | `1`, `4` |
| `remove` | Molecules to switch off one at a time, to see what each contributes | none |
| `mass_kg`, `radius_1bar_m` | Planet mass and 1-bar radius, if they differ from the model's | `planet.mass_kg`, `planet.radius_m` |
| `resolution` | Resolving power of the saved spectrum (not used for the comparison) | `200` |

## 6. Results (in the output folder of the run)

| File | Content |
|---|---|
| `Spectrum_transit.dat`, `plots/spectrum.png` | The model spectrum |
| `Spectrum_compare.dat`, `plots/spectrum_compare.png` | Data, model, residuals, the spectra without each removed molecule, and the reduced chi-square |
| `Spectrum_compare_clear.dat`, `plots/spectrum_compare_clear.png` | The same comparison for a clear atmosphere (no haze), written whenever the main one has haze |
| `Spectrum_transit_clear.dat` | The clear-atmosphere spectrum |
| `Spectrum_report.txt` | Which species have opacity in PLATON and which were ignored |

Read the report: a species PLATON does not know adds nothing to the spectrum, however abundant it is.

A clear atmosphere keeps the ordinary Rayleigh scattering of the gas and has no haze. It has its own offsets, so the
two reduced chi-square values show how much the haze improves the match, not just how much it moves the spectrum.
Without a haze (`fit_haze: false` and the default `scattering_factor` and `scattering_slope`), the main result is
already clear and only that is written.

## 7. About the fit

The offsets (one per instrument) and the haze are the only fitted quantities. The abundances and temperature come from the model, and the
reduced chi-square counts the fitted parameters. The reference wavelength of the haze (`scattering_ref_um`) is not
fitted because changing it is the same as changing the factor.

Data without short wavelengths, or with large errors, often do not pin down the slope: very different haze values then
fit about equally well. Do not read a fitted haze as a measurement without checking how the reduced chi-square changes
when you fix other values. A note is printed when a fitted value ends up at the edge of its range (slope 0 to 8).
