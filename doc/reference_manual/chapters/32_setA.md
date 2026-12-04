# Choosing the central spots (set A)

## Why it matters

A wrong central spot costs a full exploration of its pairs. On patterns of many grains the most intense spots belong to different grains and may have high indices absent from a small LUT. The providers below select spots likely to have *low* indices.

:::fig f_setA

## Providers

| Value of `central spots indices` | Idea | Needs | Parameters |
|---|---|---|---|
| `n`, `'to12'`, list | most intense spots, or given ones | nothing | — |
| `zones` | spots at the intersection of most zone lines | nothing | `proposal zones tol`, `proposal nb spots`, `proposal nb probed` |
| `triplets` | spots in most recognised triplets of low-index directions | accurate lattice parameters | `proposal triplets tol` |
| `zones+triplets` | union | lattice parameters | both |
| `neighbours` | zone lines and empty 5° neighbourhood, small network | detector geometry, top reflection | `proposal nb spots` |
| `intense+neighbours` | union with the most intense spots | same | same |
| `hklclassifier` | spots whose hkl class is recognised | torch, trained model | `proposal model`, `proposal min score`, `proposal max index sum`, `proposal device` |

When a provider proposes fewer than two spots the program falls back to the most intense ones. When `spots set B` is null and a provider is used, set B is set A: only pairs of proposed spots are tested, and a small `nlutmax` is enough.

## Zones

Each pair of spots separated by more than `minsep` defines a trial line of the gnomonic plane; spots closer than `tol` (a true angular distance, since the line is a plane through the origin) belong to it. Lines with at least `nmin` spots are kept. Spots are ranked by the number of lines through them, ties by the total number of spots of these lines (`rank_spots_by_zones()`).

## Triplets

Three spots are recognised if their three mutual angles are those of three directions with indices up to 2 of the cell, within a small tolerance (`rank_spots_by_triplets()`, `angle_triples()`). The lattice parameters must be accurate; a strained crystal or a wrong composition breaks it.

## Neighbours

`unknowncell.rank_spots()` computes for the first spots the number of spots of their largest zone lines and the distances to their nearest spots within 5°, and gives a probability that the indices are at most 2. The network was trained on one-grain patterns. On four measured maps (40 images each) it found no more grains than the 20 most intense spots, and `neighbours` alone found fewer on crowded patterns: use it combined with `intense`.

## In the Autoindexation board

The buttons *Zones intersects*, *Triplets*, *Neighbourhoods*, *Intense + neighbourhoods* and *HKL classifier (ML)* fill set A. The option *spread* keeps a minimum separation (angle or pixels) between the chosen spots. *Plot proposed spots* shows them on the pattern and in gnomonic projection, and the button that gave the current set is highlighted.
