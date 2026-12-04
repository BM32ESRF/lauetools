# Several grains of a known material in one pattern

## Why

The usual indexing removes the spots of each grain found before it searches the next one (`nbGrainstoFind`). This fails when grains share spots: twins, variants of a martensite, or grains of close orientations. A minor variant may lose most of its own spots to the first grain. On pseudo-symmetric lattices, such as a modulated martensite with a nearly cubic cell, a refinement with a free deviatoric strain can also converge to a wrong setting of the same lattice. The strain then absorbs the difference: a false strain of about 10⁻² instead of a wrong orientation.

`multigrain.py` searches the grains of a pattern **without removing any spot**, then refines each grain **on its own spots only**.

:::fig f_multigrain

## Steps for one image

1. **Candidates.** Reference orientations: on a map, the grain-clusters screened at this image by the grain-cluster refinement, and the refined matrices of the image and its neighbours (`neighbours`) in the previous `.fit` files. Laws (rotations in the crystal frame: twins, variants) can add the images of the grains found.
2. **Detection on all the spots** (`detect_grains()`). The candidate that explains the most spots not yet explained (within `tol_match` pixels) is kept, while this number is at least `min_new` and above the chance level. The chance level is the mean plus `nsigma` standard deviations of the number explained by `nb_chance` random orientations (`chance_level()`). The spots closer than `tol_exclusive` to a kept grain are no longer new for the next ones, and candidates closer than `merge_angle` to a kept grain are ignored. At most `max_grains` grains are kept.
3. **Setting** (`best_setting()`, if `check_settings`): among the matrix and its pseudo-symmetric settings (same lattice within `pseudo_tol`), the one with the smallest deviatoric strain.
4. **Exclusive refinement** (`refine_exclusive()`): `IB.index_refine` from the matrix, no search, with a blacklist of the spots closer than `tol_exclusive` to a predicted spot of another grain of the image. Spots common or close to two grains never enter a refinement. `MinimumMatchingRate` is set to `min_matching_rate`, since the grain was already tested against chance.
5. **Labels.** Each grain takes the label of its grain-cluster within `label_angle`. Clusters closer than `label_merge` share one label (`label_groups()`), for example clusters that split one domain along its orientation gradient.

## Maps

The map workflow is the grain-cluster refinement (chapter *Grain-cluster refinement on all the images*) with the option `multigrain`:

```python
CSR.refine_clusters_map('configs/indexing.yaml', fit_folders={material: previous_fit_folder},
                        root=new_folder, multigrain={'min_new': 15})
```

`refine_grains_multigrain()` applies steps 2 to 5 at each image among the screened clusters. The results have the usual layout: `grain_###` folders, grain table `grains_{material}.csv`, `fitfiles_{material}_refined`, and a summary `multigrain_refinement.json`. `references_from_clusters()` gives the references of a previous indexation, `cluster_maps()` the maps from the grain table, `nb_grains_table()` the number of grains per image, and `compare_previous_fits()` the comparison with the previous indexation. A first indexation with one grain per image is enough. Notebook: `indexation/14_multigrain_map`.

On a pseudo-symmetric lattice the screening of the grain-clusters may not tell the clusters apart: their matching rates are then nearly equal. Lower the screening threshold (`min_rate`) so that all the candidates reach the detection, which decides.

## Decisions

| Parameter | Default | Role |
|---|---|---|
| `tol_match` | 2.5 px | an observed spot is explained by a predicted one |
| `min_new` | 15 | spots explained by a new grain only |
| `nsigma`, `nb_chance` | 6, 8 | chance level: mean + nsigma std of random orientations |
| `max_grains` | 3 | grains per image |
| `tol_exclusive` | 3 px | spots this close to another grain are left out of the refinement |
| `merge_angle`, `same_candidate` | 1°, 0.1° | candidates close to a kept grain or to another candidate |
| `check_settings`, `pseudo_tol` | true, 0.03 | setting of smallest deviatoric strain |
| `min_matching_rate` | 1 % | `MinimumMatchingRate` of the exclusive refinement |
| `refinement_steps` | those of the configuration | `[[e_max keV, tolerance deg, min nb of matches], ...]` |
| `label_angle`, `label_merge` | 5°, 1° | labels of the grains over the map |
| `neighbours` | 1 | map points whose refined matrices are candidates too |

If `min_new` is too low, false grains appear on pseudo-equivalent orientations; if too high, minor variants are missed. If `tol_exclusive` is too small, spots shared by two grains bias both strains; if too large, a grain keeps too few spots.

## Test on simulated patterns

`multigrain_sim.py` (GUI `multigrain_gui.py`, notebook `indexation/15_multigrain_indexing_test`) simulates patterns of 1 to 4 grains of one material: twins (rotation about a direct or reciprocal axis), variants of a cubic parent (`parent_variants()`), pseudo-symmetric settings, or random grains, with the BM32 intensity model, a detection limit, unresolved close spots, noise, missing and false spots. It compares the usual indexing (spots removed, `index_lauetools()`) with the detection without removal (`index_without_removal()`). `compare()` reports for each simulated grain whether it was found, false grains, wrong settings, the pixel deviation and the strain error (no strain is simulated, so the von Mises strain of a refined grain is its error). According to the release notes, refining variants on their own spots lowers the 90th percentile of this error by a factor of 2 to 10.

## Limits

The material must be known. Grains of exactly coincident spots (some cubic twins) keep fewer own spots and may be slightly worse than with the usual refinement. Detection uses positions only, not intensities.
