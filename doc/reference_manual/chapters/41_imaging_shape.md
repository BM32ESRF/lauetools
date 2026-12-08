# Grain imaging without indexing

## Principle

A grain lights its spots where it is. The intensity of a region of the detector, over all the images of a map, is an image of the grain. Regions lit at the same points belong to the same grain: this gives grains before, or without, indexing.

:::fig f_imaging

## Two ways

- **ROI counters** (`mosaic_grainimaging`, steps 2 to 4): regions picked, or the most intense peaks, or a grid; `find_grains()` groups the regions lit at the same points (Jaccard index, average linkage).
- **Peak lists of all the images** (step 2b): `spot_classes()` accumulates the peaks of the map and classifies each spot.

| Class | Rule | Parameter |
|---|---|---|
| constant | occupancy above `constant_occupancy` | 0.8: substrate, grain larger than the map |
| intermittent | at least `min_images` points, spatially coherent | 3; `min_coherence` 0.15 |
| flickering | lit at random points | below the coherence |
| other | fewer than `min_images` points | noise |

`spot_grains()` groups the intermittent spots (`min_jaccard` 0.5, `min_spots` 5). `write_purged_corfiles()` writes the peak lists without the constant spots and a blacklist file; `write_grain_corfiles()` the spots of one grain only: clean patterns for the indexing. Drifting spots are covered by `constant_margin` and `blacklist_step`.

# Lattice rotations from spot shapes

## Principle

A pixel of the spot of **G** measures the component of the local lattice rotation perpendicular to **G**. Each spot is thus a 2D projection of the same 3D distribution of rotations of the illuminated volume; several spots give the distribution by tomography.

:::fig f_shape

- `rotation_moments()`: second moments of the spots give the covariance tensor of the rotations: principal axes and root mean square angles. Fast, used for maps. A non-negative decomposition gives weights of slip systems:

$$\mathbf{S} \simeq \sum_k w_k \, \mathbf{r}_k \mathbf{r}_k^T + w_0 \, \mathbf{I}$$

- `RotationTomography`: the density on a 3D grid by maximum likelihood (MLEM) on the pixel counts. Continuous streaks appear as ridges, archipelagos as islands; the misorientation distribution has its weight along the rotation axes.

Parameters that decide: `n_sigma` (pixels of a spot), `psf_px` or `instrument_deg` (instrument contribution subtracted). An isotropic term cannot be fitted with **S**: measure the instrument on a perfect spot.

GUI: menu *PeakShape*, and button *Peak Shapes* of the refinement board. Notebook `x_spotshape/rotation_axes_from_spot_shapes`; `x_simulation/slip_system_nn` trains a network on simulated streaks.
