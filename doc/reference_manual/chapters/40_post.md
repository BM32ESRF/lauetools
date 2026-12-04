# Post-processing of maps

## Which `.fit` folder is shown

`IB.default_fit_folder()` takes, in order: the folder given; the grain-cluster refinement of the map, if any (`fitfiles_{material}_refined`, where g0 is the dominant grain); the `fit_folder` of the configuration. `fit_folder_candidates()` lists the other folders of the map. The choice is printed by notebooks 2 and 3.

## Masks

A point is masked if it has no `.fit` file, fewer than `MinimumNbIndexedSpots` spots, or a mean pixel deviation above `LargestMeanPixelResidue`. A map of *why masked* separates the three causes. The thresholds change the statistics of strain: give them with any result.

## Quantities

Number of spots, pixel deviation, matching rate; deviatoric strain (crystal and sample frames), von Mises strain; lattice parameters (with *a* at its reference value); stress under σzz = 0; Euler angles; IPF colours along X, Y, Z of the sample; pole figures; misorientation to a reference point (`reference_image_index`).

IPF colours use `laue_group` (`auto` from the lattice; for trigonal crystals such as alumina give `-3m1`, since `auto` gives 6/mmm for hexagonal axes).

# Segmentation into grains

## Principle

Each matrix is replaced by its closest rotation (polar decomposition; QR is not suited). Two matrices at the same or neighbouring points, of the same material, are linked if their misorientation, minimised over the proper rotations of the lattice, is below `threshold`. Grains are the connected components.

:::fig f_segment

$$\omega = \min_{S} \ \arccos \left( \frac{ \mathrm{tr} ( \mathbf{R}_A^T \mathbf{R}_B \mathbf{S} ) - 1 }{2} \right)$$

## Decisions

| Parameter | Default | Effect |
|---|---|---|
| `threshold` (degree) | call | larger: fewer, larger grains. Since linkage is by neighbours, a grain with a slow rotation stays one grain even if its ends differ by more than the threshold |
| `connectivity_type` | `'8'` | `'4'` edges; `'8'` with corners; integer: Chebyshev distance, bridges missing points |
| `min_cluster_size` | 1 | smaller clusters are dropped |
| `symmetry` | `cubic` in the function, `auto` in the notebooks | operators; `none` gives raw angles |
| `grain_index` | all | only the matrices of one `_g{k}` |
| `spatial_connectivity` | true | false: misorientation only, anywhere in the map |
| `max_gap` (`split_non_compact_clusters`) | 1 | splits clusters made of several pieces |

## Maps inside grains

- **KAM** (`compute_kam()`): mean misorientation of a point with its neighbours, ignoring neighbours above `max_angle` (2°) and, with a segmentation, those of other clusters.
- **GROD** (`compute_grod_map()`): misorientation to the reference of the grain (closest to the barycentre, mean, or a chosen point).
- **Boundaries**: misorientation of neighbouring grains, twins Σ3 detected with the Brandon angle (8.66°).

`check_symmetry_equivalents()` warns when matrices look different and are the same crystal. `get_reference_matrices()` gives the reference matrix of each grain, ready for `ub_matrices`.

# Grain-cluster refinement on all the images

## Why

The indexing searches a limited number of grains per image: a grain weak at a point, buried under others, is missed. Once the grains of the map are known, each can be *tested* on every image. This gives more complete grains and a strain from an independent refinement of each grain-image.

:::fig f_stage2

## Steps

1. **Clustering** of the valid grains of each material (at least 15 spots, pixel deviation at most 1 px: `MIN_SPOTS`, `MAX_PIXDEV`), `threshold` 0.8°.
2. **Representative matrix**: mean of the symmetry-aligned rotations, and the local matrix at each point.
3. **Screening**: matching rate of all the clusters on all images at once. A pair is refined if at least `min_matches` simulated spots are matched within `ang_tol` *and* the rate is at least `min_rate`. Points of the cluster itself are always refined.
4. **Refinement** from the local matrix if any, then the mean one, with the refinement steps of the configuration.
5. **Spot rejection** and refit, if asked (next chapter).
6. **Duplicates**: the same crystal reached from two clusters within `DUPLICATE_ANGLE` = 0.5°: kept, the one with most spots, then the highest screening rate, then the smallest pixel deviation.
7. **Files**: `write_refined_fitfiles()` writes the distinct valid grains of each image sorted by number of spots, plus the valid grains of the indexing that belong to no cluster. The `.fit` files of the indexing are never changed.

## Decisions

| Parameter | Default | Effect |
|---|---|---|
| `threshold` | 0.8° | clustering |
| `min_cluster_size` | 15 (Cr: 3), for 1 × 1 µm steps | scaled by the area of a map point, at least 3: a grain covers fewer points on a coarse map |
| `ang_tol` | 0.5° | tolerance of the screening |
| `min_matches` | 10 | screening |
| `min_rate` | 0.35; Cr 0.6; Zr 0.40 | the main lever of the computing time: a low value sends many hopeless pairs to the refinement |
| `emax_screen` | `e_max_MR` | energy of the screening |
| `spot_rejection` | None | `lmeds+rls` recommended |
| `out_name`, `fitfiles_suffix` | `grain_refinement`, empty | new names for a repeated analysis |

The developers record in the source that with a rate of 0.35 only 8.6 % of the Cr refinements gave a valid grain, and that for Zr the interval 0.35 to 0.40 represented 40 % of the refinements for 2 % of valid grains.

## Two times

Every result states two times: the **orientation segmentation** (reading the `.fit` files and clustering), and the **refinement of all the images** (screening, refinement, spot rejection). They are in `summary.json` (`time_segmentation_s`, `time_refine_all_images_s`) and printed by `print_timing()`.

## Reliability index

$$RI = \min \left( 1 , \frac{N}{N_{ref}} \right) \times \mathrm{clip} \left( \frac{p_{max} - p}{p_{max} - p_{ref}} , 0 , 1 \right)$$

with N the number of spots, p the mean pixel deviation, and the reference values those of a well-determined grain of the map. Maps fade the colours, or filter the points, where RI is low.

## Inputs and outputs

| | Content |
|---|---|
| Input | configuration of the map, `.fit` folders, `.cor` files |
| Output | `grain_refinement/{material}/grain_###/`, `grains_{material}.csv`, `screening_{material}.npz`, `summary.json`, report; `fitfiles_{material}_refined`, `refined_index.csv` |
| Code | `CSR.refine_clusters_map()`, `refine_indexed_map()` for maps of notebooks 1 to 1d |
| Notebooks | last section of notebooks 1 to 1d; `10`, `10b` (hardware); `11` (series of maps); quickstart step 4b |

# Choosing and rejecting spots for the strain

## What limits the strain of one pattern

The number of spots, their residuals, and how they are spread over the detector. The predicted resolution is

$$\sigma = s \, \sqrt{ \mathrm{mean} \ \mathrm{diag} \left[ \mathbf{G} (\mathbf{J}^T \mathbf{J})^{-1} \mathbf{G}^T \right] }$$

with J the derivatives of the 2N coordinates with respect to the eight parameters, s the residual, and G the derivatives of the six strain components. It assumes unbiased random errors: it *predicts the error of a set of spots, it is not a rejection criterion*, since it keeps biased spots of large weight. On the test grains the strain error falls as the inverse square root of the number of spots, and is about six times smaller for ten spots spread over the detector than for ten spots in a cone.

## Methods of rejection

| Method | How an outlier is found | Comment |
|---|---|---|
| residual rule | residual > median + k MAD | several outliers mask each other |
| `loo` | deleted residual: spot predicted by the fit of the others | reveals a spot that pulls the fit |
| `lmeds` | least median of squares on exact four-spot solutions | high breakdown; depends on the random draw |
| `lmeds+rls` | `lmeds`, then all spots judged again from the least squares, iterated | reproducible; **default of the rejection functions** |
| `lmeds+loo` | both | no significant gain |

:::fig f_reject

## Analytic strain from four spots

Four directions with known indices determine `UB.B0` up to scale without any fit (`quad_matrices()`). A quadruplet amplifies the pixel error by a factor κ, large when the four spots are close together. The best quadruplet is still about three times worse than the least squares, and the median over the quadruplets is robust but biased: they are used only to **choose the spots**. The final values always come from the least squares.

## Decisions

| Parameter | Default | Effect |
|---|---|---|
| `k` | 3 | threshold in robust standard deviations |
| `min_threshold_px` | 0.3 | spots closer than this are never rejected by `lmeds` |
| `min_spots` | 15 | spots always kept |
| `max_removed` | 0.5 | largest fraction removed |
| `max_solid_angle_loss` | 0.2 | `loo`: refuses a removal that shrinks the solid angle |
| `nb_quads`, `nb_lmeds` | 4000, 400 | quadruplets drawn, then kept for their small κ |
| `seed` | 0 | random draw |

On the maps of the developers the strain noise between neighbouring points decreased from 4.2 to about 2.2 × 10⁻⁴ (Zr) and from 2.6 to about 2.5 × 10⁻⁴ (Cr) with `lmeds+rls`; 3 % of the Zr grain-images changed between two draws, against 30 % for `lmeds` alone. The quadruplet ranking runs on the GPU (`lmeds_gpu`) with identical results.

> **Reading noise correctly.** The difference between neighbouring points contains the real strain gradient: it is an upper bound of the random error, and it says nothing about the bias due to the calibration.

## Screening from spot properties

`spot_screening` scores every spot of every grain of an image: residual, offset of the fit, elongation, width, signal to noise, saturation, isolation, spot shared by two grains, overlap with a theoretical spot of another grain, and with the raw image a second component. The flags of `REJECT_FLAGS` reject the spot; `screened_cor_files()` writes the peak list without it and without the peaks around it, for a new refinement. Thresholds are in `DEFAULT_CRITERIA`.
