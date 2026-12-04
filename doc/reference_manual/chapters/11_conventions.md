# Conventions

## Units

| Quantity | Unit | Where |
|---|---|---|
| angles | degree | everywhere in files and configurations (radians inside `WireGeometry`) |
| energy | keV | `e_min`, `e_max`, spectra |
| lattice parameters | angstrom, degree | materials, `.fit` |
| pixel positions | pixel, first pixel (1, 1) | `.dat`, `.cor`, `.fit` |
| ROI centres | pixel index, first pixel (0, 0) | `grainimaging` |
| detector distance | mm | `dd` |
| wire positions, wire parameters h, p0, R | mm | `.calib` |
| `ybeam`, depth, thickness | µm | DAXM |
| strain | 10⁻³ in `.fit` files and `grains3d`; 10⁻⁴ in the maps of the segmentation | `strain_multiplier` |
| stress | MPa | `.fit` |
| sample motors | mm in BLISS, µm in plots and `coresampling` | |

## Maps and image indices

- `mapdims` = [number of points of the **fast** motor, number of points of the **slow** motor] = [steps1 + 1, steps2 + 1] of the BLISS command.
- `invmapdims` = (slow, fast) = (rows, columns) of 2D arrays.
- image index = row × `mapdims[0]` + column.
- **Plots**: the y motor (`yps`, `yech`, `sy`) is vertical and the x motor (`xps`, `xech`, `sx`) horizontal, whichever is fast (`generaltools.map_transposed()`, `map_workflow.map_transposed()`).

## Names of files and folders

`RAW_DATA` is read only. Results are written in the mirrored path of `PROCESSED_DATA`:

```text
PROCESSED_DATA/{sample}/{dataset}/scan0001/
  configs/peaksearch.yaml, indexing.yaml        one configuration per map
  corfiles/{prefix}0000.cor ...                 peak lists with angles
  fitfiles_{material}/{prefix}0000_g0.fit ...   one file per grain
  fitfiles_{material}_refined/                  grains refined on all the images, g0 = dominant grain
  grain_refinement/{material}/grain_000/ ...    one folder per grain-cluster
  slurm_jobs/                                   jobs on the cluster
  daxm/  reconstruction/  report/               wire scans, reconstruction, figures
```

With `nbfiles_per_folder: n` the files are in subfolders `images_0_9999/`, `images_10000_19999/` and so on.

## Protection of results

Existing `.fit` files are never deleted. `IB.protect_fit_files(folder)` sets the environment variable `LAUETOOLS_FIT_DELETE_ROOTS`; `.fit` files can then be replaced only below these folders. A repeated analysis uses a new folder name or suffix.

## Files

| Extension | Content | Written by | Read by |
|---|---|---|---|
| image | one Laue pattern (or stacked frames) | detector | peak search, DAXM, grain imaging |
| `.dat` | peaks: position, intensity, widths, inclination, deviation, background | peak search | calibration, conversion |
| `.psp` | peak search parameters of the GUI | PeakSearchGUI | `PB.import_pspfile()` |
| `.det` | calibration: 5 parameters, pixel size, frame, matrix of the reference crystal | Detector Calibration | everything needing angles |
| `.cor` | peaks with 2θ, χ; the calibration is in the file | `peaksearch_batch`, `quickdaxm.write_cor()` | indexing |
| `.irp` | index and refine parameters of the GUI | Autoindexation | `IB.config_from_irp()` |
| `.fit` | one refined grain: spots with hkl, residuals, energy; `UB`, `B0`, strains, lattice, stress | refinement | post-processing |
| `.yaml` | configuration | notebooks, `new_config()` | `load_config()` |
| `.calib` | wires: `h`, `p0`, `f1`, `f2`, `R`; `u1`, `u2`; `excluded_wires` | daxm notebook 1 | quick DAXM, reconstruction |
| `quickdaxm.h5` | spots, profiles, dips, depths | quick DAXM | grids, reconstruction |
| `rec.h5` | reconstructed intensity per pixel and depth | `daxmrec` | slices, browsers |
| `grains3d.h5` | voxel map and observations | `grains3d.save_volume()` | browsers |
| `allresults_*.pickle` | results of an indexing batch | `IB.save_allresults()` | notebooks 2, 3 |
| `refined_index.csv` | origin of each refined `.fit` file | `write_refined_fitfiles()` | checks |

## Energies and tolerances: which one is used where

| Stage | Energy | Tolerance |
|---|---|---|
| matching rate of candidates from scratch | `e_max_MR` | `MATCHINGRATE_ANGLE_TOL` |
| test of a previous matrix | `e_max_MR` | `MATCHINGRATE_ANGLE_TOL` |
| first refinement step (more than one step, no `refinement_steps`) | `e_max_MR` | first of `list matching tol angles` |
| next steps | `e_max` | next ones |
| with `refinement_steps` | energy of each step | angle of each step |
| solution criteria | energy of each criterion | angle of each criterion |
| screening of grain-clusters | `emax_screen` (default `e_max_MR`) | `ang_tol` |
