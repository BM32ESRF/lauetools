# Pairs, then refine

## Principle

When the classifier gives the index class of many spots, two spots of predicted hkl of the same grain give an orientation directly, without exploring a LUT. `pair_candidates()` takes the most confident spots of a material, keeps the pairs whose measured angle agrees with that of equivalents of the predicted indices, and retains the orientation that matches most of the available spots; its spots are removed and the search goes on. These orientations are refined by the normal LaueTools sequence (`usepreviousUB`, `skipindexing: true`). Grains missed by the pairs are searched by a set A step of the same classifier.

:::fig f_pairs

## Inputs and outputs

| | Content |
|---|---|
| Input | `configs/indexing.yaml` of the map; one model file per material; `sequence`, e.g. `(('Cr', 3), ('Zr', 5))` |
| Output | `{map}/{name}/fitfiles_{material}`, `allresults_{name}.pickle`, `records.json` (time and grains per image), `progress.txt`, `configs/indexing_{name}.yaml` |
| Code | `indexing_pairs_refine.index_map()`, `indexing_benchmark.pair_candidates()`, `pairs_refine_config()` |
| Cluster | `submit_map()`: one job per map on a GPU node, `status()`; `resume=True` |

## Decisions

| Parameter | Default | Effect of raising it |
|---|---|---|
| `n_top` | 15 | more spots paired: more grains, more time |
| `min_score` | 0.4 | fewer but surer spots. On the maps of the developers 0.1 gave a better recall (0.788 against 0.773) with 22 % less CPU |
| `pair_tol` (degree) | 1.0 | more accepted pairs, more false ones |
| `ang_tol` (degree) | 0.5 | tolerance of the matching of the pair orientation |
| `min_matches` | 10 | stricter pair orientation |
| `nspots` | 300 | number of predicted spots per image; 100 or 200 were worse and slower |
| `cap_per_material` | per call | no more than the wanted number of grains per material, set A included |
| `fallback` | true | `false`: pairs only |

## Benchmark method

`indexing_benchmark` runs several strategies on the same images. The reference grains of an image are the union of the grains found by all strategies (same material, misorientation below a threshold, at least `min_spots` spots): the *recall* of a strategy is the fraction it found. This reference is not a ground truth: a grain missed by every strategy is not counted.

Timing recorded by the developers (one map of 10 201 images, two phases, up to 8 grains per image): about 30 minutes in total on one GPU node, of which 11 to 12 for indexing; about 70 minutes on three CPU nodes, the grain-cluster refinement being the longest part on CPU.
