# Cost of the indexing methods and how to choose one

This chapter compares the indexing methods of LaueTools by their cost: how the computing time grows with the number of spots of an image, the number of grains in an image, the size of the unit cell, the exposure, and the number of images and grains of a map. It ends with a guide to choose a method from these numbers.

The constants were measured on one CPU core of a BM32 workstation (numpy path, `LAUETOOLS_MR_DEVICE=cpu`), on simulated patterns of one grain, with the detector at about 77 mm. The times of whole maps are those recorded by the developers on real maps (Cr/Zr maps, a NiMnGa map, Cu maps). Treat them as orders of magnitude: the ratios between methods matter more than the values.

## Notation

| Symbol | Meaning |
|---|---|
| N | spots of the image after the peak search (`MAXNBSPOTS` caps it) |
| N_th | spots of one simulated grain on the detector between `e_min` and `e_max_MR` (harmonics kept) |
| g | grains present in the image; G: grains asked (`nbGrainstoFind`, steps of the `sequence`) |
| A, B | spots set A (`central spots indices`) and set B (`MAXINDEXPROBED` or `spots set B`); \|A\|, \|B\| their sizes |
| L(n) | candidate orientations given by one pair of spots: pairs of planes of the angular LUT (`nlutmax` = n) whose angle agrees with the measured one within `AngleTolLUT` |
| t_MR | time of one matching rate (one candidate matrix against the N spots) |
| t_fit | time of one refinement (all steps) of one grain |
| f_n | fraction of the strong spots of a grain whose Miller indices are at most n |
| N_img, K | images of a map, distinct grains (orientation clusters) of the map |

## The two elementary costs

**Matching rate.** Each candidate matrix is simulated (N_th spots), then every simulated spot is compared with every experimental spot:

t_MR ≈ 0.7 ms + b · N_th · N, with b ≈ 12 to 25 ns on one core.

| Material | N_th (22 keV) | N = 100 | N = 300 | N = 1000 | N = 3000 |
|---|---|---|---|---|---|
| Cu (fcc, a = 3.6 Å) | ~70 | 0.9 ms | 1.1 ms | 2.0 ms | 8.6 ms |
| Zr (hcp) | ~280 | 1.4 ms | 2.4 ms | 10 ms | 22 ms |
| Al2O3 (corundum) | ~260 | 2.0 ms | 2.9 ms | 5.4 ms | 12 ms |
| NiMnGa 5M (a 4.3, b 5.6, c 21.2 Å) | ~3200 | 4.0 ms | 12 ms | 40 ms | 115 ms |

(fast mode, Euclidean distance in (2θ, χ); the exact angular distance costs 1.2 to 1.6 times more.)

N_th grows as the volume of the cell times (e_max³ − e_min³): for Cu, 9 spots at 15 keV, 23 at 20 keV, 57 at 27 keV; for the 5M cell, 1000 at 20 keV, 2500 at 27 keV. Lowering `e_max_MR` (e.g. 18–20 keV) is the cheapest way to make the matching rate faster and more selective for large cells. On a GPU (`matchingrate_gpu`, automatic above `LAUETOOLS_MR_GPU_MIN` = 50 matrices) all the candidates of a central spot are evaluated in one call: the cost per matrix drops by one to two orders of magnitude and stops depending on the Python loop.

**Refinement.** t_fit ≈ (number of steps) × (linking: N_th · N) + (least squares: iterations × matched spots × ~11 parameters). From 0.1 s (cubic, one grain) to a few seconds (large cell, crowded pattern). Since the matching rates went to the GPU, refinement is the main cost of the indexation of crowded maps.

## Indexing from scratch with the angular LUT

**Candidates per pair of spots.** Measured with a LUT tolerance of 0.5° (L is proportional to the tolerance: divide by 2.5 for the default `AngleTolLUT` 0.2°):

| Material | nlutmax 3 | nlutmax 4 |
|---|---|---|
| Cu (cubic: central spot restricted to low-index families) | 4–5 | 10–14 |
| Al2O3 (trigonal, extinction rules of corundum) | 7–12 | 55–65 |
| Zr (hexagonal, no extinction) | 410–430 | 1500–1600 |

L(n) grows with the square of the number of *allowed* planes up to index n (roughly n⁴ to n⁶) and with the density of their angles; it falls with the order of the point group and with the extinction rules. The symmetry alone does not predict it: Al2O3 (trigonal, many extinctions) is as cheap as Cu, Zr (hexagonal, no extinction, all hkl ≤ n allowed) is 50 to 100 times more expensive. Each +1 on `nlutmax` multiplies the cost by 2.5 to 7. Measure L for a new material: one central spot on one image with `verbose` gives the number of matrices.

**One central spot** costs \|B\| · L(n) · t_MR. Measured on one core (tolerance 0.5°, one simulated grain, N ≈ \|B\|):

| Material, nlutmax | \|B\| = 10 | \|B\| = 20 | \|B\| = 40 |
|---|---|---|---|
| Cu, 3 | 0.1 s | 0.1 s | 0.1 s |
| Cu, 4 | 0.2 s | 0.3 s | 0.4 s |
| Al2O3, 3 | 0.1 s | 0.3 s | 0.3 s |
| Al2O3, 4 | 0.6 s | 1.3 s | 2.4 s |
| Zr, 3 | 2.9 s | 5.9 s | 12 s |
| Zr, 4 | 11 s | 21 s | 47 s |

**One grain.** The search stops at the first central spot whose best matrix reaches `stop_Nb_Matches`. A central spot is useful only if it belongs to the sought grain and has indices ≤ n, and if set B contains at least one partner of the same grain with indices ≤ n. With g grains of similar intensity, a spot of the top of the list is useful with a probability of about f_n / g. Hence:

- central spots tried before a success: about g / f_n (worst case: all of A, when the grain is absent or has no low-index spot in A);
- set B needed: \|B\| ≳ a few × g / f_n;
- cost of one grain: ≈ (g / f_n)² · L(n) · t_MR.

**One image.** The spots of each grain found are removed before the next search, so the j-th search sees g − j + 1 grains. Summing, the cost of finding all the g grains grows as g³ · L(n) · t_MR, and since N (and t_MR) grows with g, as **g³ to g⁴** in crowded patterns. A failed search is the most expensive one: asking more grains than present (G > g) always ends by exploring all of A × B. Set `nbGrainstoFind` (or the steps of the sequence) to what the image contains, and stop a material when its last grain was not found.

This is an upper bound for crowded patterns (shared, weak and missing spots, grains of unequal size). Measured on simulated Zr patterns of 1 to 8 grains of equal size (sCMOS detector, 22 keV, 0.3 px noise, 10 % missing and 10 spurious spots, 10 patterns per g, all grains found, no false grain), the median CPU time per pattern grew only from 6.3 to 19 s for the 10 most intense spots (LUT n = 3), from 8.3 to 15 s for zones + triplets, and from 2.4 to 3.8 s for pairs of predicted hkl (`indexing_pairs_refine`; plus about 20 ms of GPU inference once the model is loaded, about 10 s for the first call of a process). On real crowded patterns a single search with the intensity rank takes minutes per image (Cr/Zr map, about 5 Zr + 5 Cr grains per image: 135 s per image for the 10 most intense spots, 300 spots read).

**Low exposure, few spots per grain.** N is small, so each matching rate is cheap and set B can contain all the spots; the time is not the problem. The risk is false solutions: N_th does not depend on the exposure, so the matching rate (matched / N_th) of a true grain is low, and the minimum number of matches must be lowered towards the level reached by chance. A random orientation matches on average

λ ≈ N_th · N · π · tol² / Ω

spots, Ω being the area covered by the detector in the (2θ, χ) plane (about 6000 deg² for the top detectors of BM32). The best of M candidates reaches about λ + √(2 λ ln M). Example: Zr, N_th ≈ 200 at 19 keV, N = 1000 spots: with the default tolerance 0.2°, λ ≈ 4 and the best of M = 10⁴ random candidates reaches ~13 matches; with 0.5°, λ ≈ 26 and ~48 matches. λ is proportional to N_th, N and tol², so the matched spots of a grain of low exposure must stay clearly above this level: keep `MATCHINGRATE_ANGLE_TOL` small (good calibration), lower `e_max_MR` (the weak high-energy spots of a short exposure are missing anyway, while they count in N_th), cap N with `MAXNBSPOTS`, and use `solution_criteria`. The chance level is computed automatically by `multigrain.detect_grains()`.

## Spots set A from proposals or from a classifier

Choosing A well removes the factor g / f_n:

| Provider (`central spots indices`) | Extra cost per image | Effect |
|---|---|---|
| n most intense spots (integer) | none | good for one dominant grain, poor beyond 2–3 grains |
| `zones`, `triplets`, `zones+triplets` | zone lines among `nb_probed` spots, triplets checked in the LUT: ~N² geometry, < 1 s | low-index spots of the strong zones; works without training |
| `neighbours`, `intense+neighbours` | ranker, ~10 ms | no better than the 20 most intense spots on the maps tested |
| `hklclassifier` (2D CNN) | 15–25 ms per pattern on a GPU, 0.1–1 s on 8 CPU threads (~N spots) | precision of set A 0.5–0.8 on crowded Cr/Zr patterns; the hkl is known, so L(n) is restricted to the partners of one family |
| LaueNN-GPU (`lauenngpu`) | as above | precision 5–10 % on crowded patterns: not for polycrystals |

The classifier needs a model trained for the material and the detector geometry (hours on a GPU, once).

## Pairs, then refine (`indexing_pairs_refine`)

Per grain: n_top (15) best spots of the classifier → n_top² / 2 ≈ 100 pairs, each giving a few orientations (equivalents of the predicted hkl within `pair_tol`), each one matching rate. Cost per grain ≈ 100 × (few) × t_MR, **independent of `nlutmax` and almost of the symmetry**, then one refinement; per image ≈ t_CNN + G · (pairs + t_fit) + set A steps for the grains the pairs missed. The cost grows linearly with g (times t_MR, which grows with N).

Recorded: a two-phase map of 10 201 images with up to 8 grains per image (Cr 3 + Zr 5), ~900 spots per image: 17.7 s of CPU per image on a GPU node; 30 min on one GPU node in total (11–12 min of indexing), 70 min on three CPU nodes.

## Known orientations

| Method | Cost per image | Use |
|---|---|---|
| `usepreviousUB` with `ub_matrices` or `fromfitfile`, `skipindexing: true` | K_known · t_MR + G · t_fit, seconds | single crystal, substrate, re-refinement of a map already indexed |
| sequence with a substrate step first (`indexing_sequence`) | substrate as above, then the material on fewer spots | removes the substrate spots (N smaller for the next steps) |
| `usepreviousUB: neighbours` (`indexing_neighbours`) | seeds from scratch; other points: ≤ `max_candidates` checks (~0.1 s each) + one refinement (~2 s) | maps whose grains are larger than the map step |

**Cost of a map with neighbours**: S · C_scratch + N_img · (c · 0.1 s + t_fit) + K_new · C_scratch, with S seeds (N_img / `seed_step`² on a rectangular grid) and K_new orientations not found around a point. It pays when S + K_new ≪ N_img, i.e. when a grain covers many map points. On a NiMnGa seed, from scratch took 115 s on one core (58 s on 4) against ~2 s for a point checked from its neighbours.

## Grains over a set of images

A grain seen on many images should be found from scratch once and then only checked:

- **Grain-cluster refinement** (`cluster_strain_refinement`, after any indexation): orientation segmentation (reading the .fit files: ∝ N_img · G), then screening of the K representative matrices on all the N_img images at once on the GPU (K · N_img matching rates, one batched call per material), then refinement of the kept (grain, image) pairs only (Σ footprints · t_fit). `min_rate` sets how many pairs are kept: it controls the second term. Always report the two times: segmentation and refinement of all the images.
- **Multigrain** (`refine_clusters_map(..., multigrain=...)`): per image, C screened candidates evaluated on all the spots in a greedy loop (≤ C × G_kept matching rates), then one exclusive refinement per grain kept. For twins, variants and grains sharing spots, which spot removal misses. If the screening does not discriminate (pseudo-symmetric large cells), C grows (~20 candidates per image with `min_rate` 0.1) and so does the cost.

## Other methods

| Method | Cost | Use |
|---|---|---|
| Unknown cell, four spots (`unknowncell`) | quadruplets of the best-ranked spots × index choices × sublattices; ~28 s on one thread, 7.5 s on 4, against 0.5 s for a known cell | one grain of unknown cell, ≥ 30 spots, accurate calibration |
| Image matching / Hough (`indexingImageMatching`) | correlation with a database of orientations: ∝ size of the orientation grid, independent of N | legacy, feasibility only |
| Grain imaging without indexation (`grainimaging`) | R ROIs × N_img images (pixel reads, no orientation) | count the grains and their footprints before choosing G and the method |

## Summary of the scaling

| Method | per image | grains per image g | spots per image N | cell size / symmetry | map of N_img images, K grains |
|---|---|---|---|---|---|
| LUT, intense spots | \|A\|·\|B\|·L(n)·t_MR worst case | g³–g⁴ | ∝ N (t_MR) | L(n): 5 to 1600 per pair (allowed planes), ×2.5–7 per nlutmax; t_MR ∝ N_th | N_img × image cost |
| LUT, classifier set A | t_CNN + much smaller A | ~g² | ∝ N | L restricted to one family | N_img × image cost |
| Pairs, then refine | t_CNN + g·100·t_MR + g·t_fit | ~g to g² | ∝ N | weak (N_th in t_MR) | N_img × image cost, GPU |
| Known UB / substrate | K·t_MR + G·t_fit | ~g | ∝ N | ∝ N_th | N_img × seconds |
| Neighbours | checks + 1 fit | ~g | ∝ N | from scratch for seeds only | (S + K_new)·C_scratch + N_img·(check + fit) |
| Grain-cluster refinement | screening + fits | ~g | ∝ N | ∝ N_th | K·N_img screening (GPU) + Σ footprints·t_fit |
| Multigrain | C·G·t_MR + G·t_fit | ~g·C | ∝ N | ∝ N_th; C large if pseudo-symmetric | as above |
| Unknown cell | ~10 s per image | 1 grain (others by removal) | weak | none needed | not for maps |

## Choosing a method

**1. One image, or a few.**

| Case | Method |
|---|---|
| known material, 1–3 grains, small L (cubic, or many extinctions: L(3) ≲ 20) | LUT from scratch, set A = 5–10 most intense, `MAXINDEXPROBED` 20–40, `nlutmax` 3–4 (< 1 s per grain) |
| known material, large L (L(3) ~ 100–500, e.g. hcp metals), 1–2 grains | LUT, `nlutmax` 3, set A 5–10, \|B\| 20–30, GPU matching rates (seconds to a minute) |
| more than 3 grains, or large L and crowded (N > 500) | classifier set A if a model exists, else `zones+triplets` |
| twins / variants / shared spots | index the dominant grain, then multigrain or `Assigntwinnedgrain` with the twin law |
| unknown cell | unknown-cell method on the dominant grain, then known-cell indexing |

**2. A map.**

| Map | Method |
|---|---|
| single crystal, or substrate + layer | known UB (`ub_matrices`, `skipindexing`), substrate step first |
| large grains (several map points per grain), any cell | seeds + neighbours (notebook `1d`); validate the seeds first |
| fine polycrystal, small L, g ≤ 3 per image | LUT from scratch on every image (notebook `1`), CPU nodes |
| fine polycrystal, large L or g > 3, or two phases | pairs, then refine on a GPU node (`indexing_pairs_refine.index_map()`, `submit_map()`), sequence of materials |
| large or pseudo-symmetric cell | never from scratch on every image: seeds + neighbours, or a first indexation of few images then grain-cluster refinement |
| after any of these | grain-cluster refinement (notebook `11`) to complete the grains on all the images; multigrain (notebook `14`) for twins and variants |

**3. Thresholds in numbers.**

| Quantity | Threshold | Consequence |
|---|---|---|
| \|A\| · \|B\| · L(n) | > 10⁴ candidates per grain | use a GPU (matching rates) or reduce A with a provider |
| N_th at `e_max_MR` | > 500 | lower `e_max_MR`, or avoid indexing from scratch on every image |
| `nlutmax` | 4 when L(3) is already large | ×2.5–7 the cost of 3: use it only if 3 fails |
| G − g | > 0 | each missing grain costs a full exploration of A × B: ask the true number of grains |
| matched spots of a true grain | < λ + √(2 λ ln M) + 10 | result not reliable: lower `e_max_MR`, tighten the tolerance, use `solution_criteria` |
| distinct orientations K / N_img | < 0.1 | neighbours (or grain-cluster refinement) are faster than indexing every image |
| images per map | > 1000 with g > 3 | GPU node and pairs, then refine; else CPU nodes and LUT |
