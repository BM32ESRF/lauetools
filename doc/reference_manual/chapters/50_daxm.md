# Wires calibration

## Principle

A wire crossing above the sample casts a shadow. A pixel is masked when the ray from the source to the pixel crosses the wire: the wire position at the edges of the dip gives the source position, if the wire is known. Each wire has a height `h`, a shift `p0` along the beam, angles `f1` and `f2`, a radius `R`; the trajectory has the angles `u1`, `u2` (`CircularWire`).

:::fig f_wires

## Methods

| Method | Assumption on the sources | When |
|---|---|---|
| `dips` | all at `ybeam` = 0, the surface of the reference crystal | germanium wire scan |
| `envelope` | the shallowest source of each wire is at the surface | any sample, without reference crystal |
| `wires_from_fluo()` | fluorescence source at 0 | thin fluorescent layer |
| `wires_from_reference()` | wires of a former calibration, moved | same wires, shifted |
| fluorescence refinement | known element and thickness, optional layer on top | fine calibration |

Parameters fitted: `var` (`h`, `p0`, `f1`, `R`, possibly `f2`). `EXCLUDED_WIRES` keeps a wire in the file (its shadow is known) without using its depths. `ENVELOPE_OUTLIERS` (0.02) is the fraction of dips allowed beyond the envelope line.

> **Depth zero.** The zero of a calibration is local: it is where the beam enters the reference surface. At another point of the sample the surface height differs, and `p0` is shifted (notebook 3 measures this shift for each scan with the envelope of its own dips).

# Quick DAXM

## Principle

A reconstruction solves for the intensity of every pixel at every depth. The quick DAXM skips it: the intensity profile of each Laue spot along the wire scan has a *dip* per wire; the edges of the dip are converted to positions along the beam with the wires calibration. The fluorescence is the same in the probe box and on the border of the box: its smooth dips cancel.

:::fig f_quick

## From a profile to a depth

1. signal = mean of a probe box on the spot − median of the border of a box around it;
2. dip = images where the signal is below `low_fraction` × plateau, with edges higher than `min_edge_fraction` × plateau, at least `min_width` images, plateau above `min_snr` × noise and `min_signal`;
3. each edge is located at half height (sub-image accuracy);
4. for each wire the position `ybeam` at which the wire is tangent to the ray is computed from the entry and from the exit edge; the wire is the one for which they agree within `max_mismatch`, in `ybeam_range`;
5. the depth of a spot is the mean over its dips; `spread` and `extent` qualify it.

The levels `onset_fraction` and 1 − `onset_fraction` of the edges give the shallowest and deepest sources. The thickness of a uniform source is obtained after removing the blur of the instrument (about 0.65 µm, `fluo_resolution()`), by `thickness_from_width()`.

## Regions common to a map

For a set of points (a map of wire scans) `map_rois()` segments the superimposed pattern of the map: one region per spot covering its extent and motion, with the parameters `roi_border`, `roi_background` (`rows`: background of each row, because the shadows of wires on the fluorescence are bands along the rows) and `roi_signal`.

## Checks

- `wire_motion()`: advance of the shadows along the scan, from the fluorescence edges and from the widths of the Laue dips. The positions of an `fscan` come from the motor steps, so this is the only check of where the wires really are. A wrong position at the start of a scan (return of the wire) is removed by `skip_images`.
- `mismatch_vs_image()`: entry−exit mismatch as a function of the image index.
- `check_acquisition()`: wire steps, image period, dead time, monitor, refill, missing images, dip of the fluorescence counter.

## Inputs and outputs

| | Content |
|---|---|
| Input | images of one wire scan, `.calib`, `.det`, BLISS `.h5` for wire positions |
| Output | `quickdaxm.h5`; `quickdaxm_spots.cor` with the depth; `depthslices/*.cor` |
| Code | `quickdaxm.run()`, `analyse()`, `write_depth_slices()`, `daxm_workflow.run_quickdaxm()` |
| Notebook | `x_daxm/2_quick_daxm` |

# Grids of wire scans and 3D grains

## Workflow

:::fig f_grid

1. quick DAXM of all the scans, distributed over nodes (`run_quickdaxm_grid()`, scans interleaved between the jobs, several at a time in each job: `scans_in_parallel`);
2. checks of each scan (`grid_checks()`);
3. depth layers: peaks of the distribution of `ybeam` (`depth_layers()`, notebook settings `LAYER_BANDWIDTH`, `LAYER_MIN_SPOTS`, `LAYER_PROMINENCE`);
4. indexing of the layers;
5. observations: one grain of one layer is a *segment of the beam*, placed at the depths of **its own** indexed spots;
6. cleaning, 3D grains, voxels.

## Decisions

| Parameter | Default | Role |
|---|---|---|
| `min_spots`, `max_pixdev` (`clean_observations`) | 20, 1.0 | bad grains out |
| `overlap` | 0.5 | a grain sharing more than this fraction of its spots with a better grain of the same layer is left out |
| `threshold` (`segment_grains`) | 1° | same crystal |
| `max_distance` | 1.6 × grid step | neighbouring cores, diagonals included |
| `beam_sign` | +1 | direction of the beam along the rows: `compare_beam_sign()` gives the sign with fewer grains |
| `voxel` (µm) | 1.0 | size of the voxels |
| `max_distance` (`voxelize`) | 0.6 × grid step | beyond it, the voxel is not measured |
| `along_beam` | 0.4 | weight of the distances along the beam: below 1, gaps along the beam are filled |
| `smooth` | 1.0 | smoothing of the boundaries |

A false depth of a layer is the main risk. With `clean_observations()` the recorded case of "grains" above the depth zero turned out to be spots of the coating indexed as the bulk (9 to 16 spots, whereas real grains had 26 to 71).

> **Resolution.** The cores do not cross: there is no tomographic redundancy. The lateral resolution is the step of the grid; the resolution along the beam is that of the depths (about 1 to 2 µm). Voxels of 1 µm interpolate between cores.

## Views and statistics

`plot_envelopes()`, `SectionBrowser`, `DepthBrowser`, `GrainBrowser`, `VolumeBrowser3D`, `plot_cores_3d()`; `grain_statistics()`, `layer_statistics()`, `voxel_table()`, `describe()`, `plot_distributions()`. `on_border` marks the grains cut by the edge of the grid: their size is underestimated.

# A 3D microstructure without indexing: spot clusters

## Principle

During a grid of wire scans the detector does not move. A crystal gives its spots at the same pixels in every scan where the beam crosses it, at the same depth. Clustering the spots by the volume they share gives the grains, with a clean pattern for each, without any material.

:::fig f_spotclusters

## Decisions

| Parameter | Default | Role |
|---|---|---|
| `bin_um`, `smooth` (profiles) | 1.0, 1.0 | depth profiles of the spots |
| `fraction`, `min_weight` | 0.25, 0.1 | depth segments of a spot: where its profile is above this fraction of its maximum, with this part of its intensity |
| `tolerance` | 2.5 pixels | same reflection in several scans |
| `bin_um` | 2.0 µm | bins of the occupancy |
| `kind` | `jaccard` | similarity; `overlap` favours reflections seen in part of a grain |
| `threshold` | 0.5 | mean similarity within a cluster |
| `min_scans`, `min_voxels`, `min_reflections` | 2, 3, 4 | what is clustered, what is kept |
| `min_fraction`, `min_spots` | 0.3, 2 | voxel assigned to a cluster |

Results have the format of `grains3d`: all its views apply. `write_cluster_cor()` writes one pattern per cluster. Limits: two crystals with the same spatial extent are not separated, close spots of different grains can merge, and a grain seen in one scan only is not clustered.

# Depth reconstruction around the spots

## Model

The signal of a pixel in image i, with the wire at position p_i, is the sum over the sources of their intensity times the transmission of all wires:

$$S_i = \sum_j T(p_i, y_j) \, x_j , \qquad T = \prod_{wires} \exp ( - \mu \, \ell ) , \qquad x_j \geq 0$$

with ℓ the chord of the ray in the wire. `x` is solved by non-negative least squares for each pixel, after the background of each image (linear along X in each row) is subtracted and the image is normalised by the monitor.

:::fig f_rec

## Differences with the former reconstruction

The boxes are placed around the spots of the quick DAXM, fitted to the extent of each spot (`boxsize: 'blob'`); only the pixels of the spots are reconstructed, each belonging to the nearest spot; all the wires are used together; images where no wire masks the box are summed; the spots are processed in parallel; the wire positions can be corrected by the measured advance of the shadows (`wire_positions: 'corrected'`). The original reconstruction is by L. Renversade (`Daxm/classes/reconstruction`).

## Decisions

| Parameter | Default | Role |
|---|---|---|
| `boxsize` | `blob` | or half size of square boxes |
| `blob_fraction`, `blob_min_signal` | 0.1, 20 | extent of a spot |
| `box_min`, `box_max` | 4, 25 | limits of the box half size |
| `background` | `clean` | nearest spot-free pixels of the row, or `border` columns |
| `ybeam_range` | `auto` | quantiles 2 and 98 % of the quick DAXM depths, with `ybeam_margin` |
| `ybeam_step` | 1.0 µm | finer bins are not resolved |
| `energy` | 15 keV | absorption of the wires when the energy of the spot is unknown |
| `min_modulation` | 0.02 | depth bins the wires do not modulate go to an *unresolved* term |
| `wire_positions`, `skip_images` | `motor`, 0 | correction of the motion |
| `min_fraction` (slices) | 0.2 | spot kept in a slice |

`compare_quickdaxm()` measures the agreement: on one grid scan (about 2000 spots, 90 s on 32 processes) the depths agreed within 0.3 µm (median absolute deviation); with the corrected positions, spots shadowed in the first images had one peak 2 µm wide instead of a peak split over 9 µm (release notes).

Then `write_depth_peaklists()` writes one peak list per slice, and `index_rec_slices()` indexes them.

## Pillars and point grids

For wire scans at a set of points of a map (`fscan2d {motor} ... zf ...`), one wire scan per point, the browsers of `Daxm/pillarbrowsers` show sections of the spots placed in the sample (`SpotSectionBrowser`), the existence of each region over the points (`RoiPresenceBrowser`) and the pattern of a voxel (`VoxelBrowser`).

# Core sampling: wire scans and maps of the same sample

A map pixel and a wire scan at the same motor positions probe the same inclined core: the pattern of the pixel is the sum over depth of the patterns of the layers, each attenuated by the material above. Two uses (`Daxm/coresampling`):

- `cores_from_map()`: the orientations of the map grains around a point are starting matrices for the depth layers (weak deep layers are then indexed with few spots);
- `map_from_cores()`: the orientations of the grains of a core are tested on the map pixels around, which gives the footprint of each buried grain.

Both need `max_seeds`, `min_spots`, `threshold` and `depth_ranges` (a material is searched only in its depth range). `plot_core_logs()` draws the cores as drill-core logs.
