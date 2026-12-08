# Indexing from scratch

## Principle: angles between pairs of spots

The angle between the scattering vectors of two spots does not depend on the orientation. A look-up table (LUT) contains the angles between all pairs of reciprocal directions of the reference cell with indices up to `nlutmax` (systematic absences applied). For two spots A and B the pairs of indices whose angle equals the measured one within `AngleTolLUT` are candidates; each pair defines an orientation matrix. With unit vectors g1, g2 of the two reciprocal directions and q1, q2 of the two spots, the rotation is the solution of

$$\mathbf{U} \, [ \hat{g}_1 , \hat{g}_2 , \hat{g}_1 \times \hat{g}_2 ] = [ \hat{q}_1 , \hat{q}_2 , \hat{q}_1 \times \hat{q}_2 ]$$

(up to the normalisation of the cross products). `orient_matrices_from_2hkl()` solves it for all the candidates at once. Each candidate gets a matching rate; the best is refined.

:::fig f_indexspots

The number of searches from scratch of an image is at most `nbGrainstoFind`. When a known matrix fails its refinement the next known one, or a search from scratch, follows. When a grain *searched from scratch* fails its refinement, the image ends there; one more attempt is made if a grain has just been indexed. A bad candidate can thus hide the following grains: this is one more reason to choose set A well.

## Spots sets A and B

Set A contains the *central* spots, each being one member of a pair; set B the partners. Set A is given by `central spots indices`; set B by `MAXINDEXPROBED` (spots 0 to this index, included) or explicitly by `spots set B`. Indices are positions in the list of the spots *not yet indexed*, sorted by decreasing intensity.

> **Trap of notations.** In a YAML file an integer `n` means spots 0 to n−1. The text `to12` means 0 to 12 included, `80to90` means 80 to 90 included, `0:10` means 0 to 9. In Python code an integer means that single spot (`parse_spots_set()`). The largest index of set A must not exceed `MAXINDEXPROBED`.

The cost grows with the product of the sizes of A and B and with the size of the LUT, hence very fast with `nlutmax` for low symmetries. The chapter *Choosing the central spots* explains how to make A small and good.

## Candidates

1. angles of the pairs: `setTable_Angdist()`;
2. planes recognised in the LUT within `AngleTolLUT`;
3. matrices, vectorised when `LAUETOOLS_VECTORIZED_MATRICES=1`;
4. filter: positive determinant and orthogonality;
5. matching rate with `MATCHINGRATE_ANGLE_TOL` up to `e_max_MR`, on the GPU when available and for at least about 50 matrices (`LAUETOOLS_MR_DEVICE=auto`), else by processes;
6. solutions with fewer than `MinimumNumberMatches` links are dropped;
7. exploration stops as soon as a solution has `stop_Nb_Matches` links.

`crudeMReval` selects the fast evaluation of the distance (Euclidean distance in θ, χ). `IB.central_spots_statistics()` tells, after a batch, which positions of A and B gave the solutions: reduce the sets from it.

## Refinement and acceptance

:::fig f_refine

At each step the spots closer than the tolerance are linked, the eight parameters are fitted, and the links are built again with the refined matrix. A step is passed if the matching rate is at least the value of `MatchingRate_List`, the number of links is at least the minimum of the step (`refinement_steps`), and either the rate is above 10 % or at least 6 spots are indexed. These last two values are constants of `IndexSpotsSet()`.

For low symmetries or large cells, raise the energy while the tolerance decreases:

```python
IB.refinement_ramp(19, 27, 3, (0.3, 0.1), (10, 15))   # [[19, 0.3, 10], [23, 0.2, 12], [27, 0.1, 15]]
```

### Solution criteria

`solution_criteria` is a stricter, independent check made on the final matrix: the steps `[e_max, tolerance, minimum number]` are replayed from the matrix, and the mean pixel deviation of the last step must be at most `solution_max_pixdev`. With `solution_reject: true` the grain is removed, and an image whose known matrix failed is indexed from scratch. With `false` the result is only reported in the info text (`g0 criteria pass [18keV/0.2deg:123, ...]`, read by `parse_criteria_info()`).

## Known orientations

`usepreviousUB` gives matrices to test before any search: `fromfitfile` (the matrices of the previous `.fit` files), names of `ub_matrices`, or `neighbours`. A matrix goes to the refinement if its matching rate exceeds `MinimumMatchingRate`. With `skipindexing: true` nothing is searched from scratch: this is how grains are refined again on other images.

`ignorefitfileresults: false` resumes a batch: previous `.fit` files are kept when they satisfy `fit_acceptance` (`min_nb_spots`, `max_pixdev`), the other images are indexed again.

## Removing spots before indexing

`blacklist` (file of peaks, `.fit` of a substrate, or positions) with `blacklist_tolerance` removes spots; the purged lists are written in `purged_corfiles` and the indices of the final `.fit` files are restored to the rows of the original list (`restore_spot_indices()`).

## Inputs and outputs

| | Content |
|---|---|
| Input | `.cor` file, material, parameters |
| Output | `{prefix}####_g{k}.fit`; result `[image, [(grain, UB)], [(grain, [nb, rate])], info]`; `allresults_{stamp}.pickle` |
| Code | `IB.index_refine()`, `ISS.spotsset.IndexSpotsSet()`, `indexingAnglesLUT`, `FitOrient` |
| Notebooks | `3_indexing/01_index_refine`, quickstart step 4 |
| GUI | Autoindexation board |
