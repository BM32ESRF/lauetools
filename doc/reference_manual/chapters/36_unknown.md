# Unknown cell from a single pattern

## Principle

Only the directions of the scattering vectors are used: the cell is found up to a scale. Three spots A, B, C are taken as a provisional basis (100), (010), (001) of the reciprocal lattice and a fourth, D, as (α β γ) with integers of absolute value 1 to 3. Four directions give eight equations, for three unknowns of orientation and five of cell shape. The true indices of the four spots need not be known: the provisional lattice only has to be commensurate with the true one; sub- and superlattices of index up to 4 are added.

$$\mathbf{D} \parallel \alpha \mathbf{A}' + \beta \mathbf{B}' + \gamma \mathbf{C}'$$

with A', B', C' along the measured directions and their lengths deduced from D.

:::fig f_unknown

## Score

The matching rate alone favours lattices with few predicted spots. The score is the Jaccard index, maximised over an energy cutoff:

$$J = \frac{N_{matched}}{N_{predicted} + N_{observed} - N_{matched}}$$

Nodes are chosen by energy, not by a list of indices, so that cells with very different edges (indices up to 60) are found.

**Intensity-aware score** (`scoring='intensity'`, `unknowncell_score.IntensityScore`). A predicted node that is not seen costs little if it is expected to be weak, and a lot if it is expected to be strong. The structure is unknown, so the expected intensity of a node (spectrum and detector of BM32, λ⁴/sin²θ, polarisation, absorption, atomic factor, harmonics summed: `spotintensity`) is multiplied by a structure factor of unknown value with an exponential distribution (Wilson statistics). The probability of seeing the node is

$$p = \epsilon \, \exp ( - t / I_0 )$$

with t the detection threshold and ε the fraction of spots lost for other reasons. The score is the log-likelihood ratio of the observed directions (lattice plus uniform background against background only), maximised over the energy scale and the threshold. A supercell adds nodes as strong as the others and not seen, so it is penalised. Only the presence of the observed spots is used, not their intensities.

## Absolute scale

In a zone, the spots of the first layer beside the zone line are separated from it by a clear gap, whose width gives the largest energy of the pattern:

$$E_{max} \geq \frac{h c}{2 P \, w \, \sin\theta}$$

with P the direct period along the zone axis and w the width of the gap. Setting this energy to `emax` gives the scale. It is a lower limit of the cell when the weak high-energy spots are missing: the scale is less reliable than the shape.

## Decisions

| Parameter | Default | Meaning |
|---|---|---|
| `emax` | 20 keV, at most 27 | end of the pattern, for the scale only |
| `nb_top` | 10 | spots of the quadruplets |
| `max_per_zone` | 5 | spots of one zone among them: three spots of a zone are useless in a quadruplet |
| `max_coef` | 3 (6 when four spots are chosen) | largest coefficient of D, set inside `index_unknown()` |
| `nb_refined` | 600 | lattices refined |
| `spots` | null | four spots chosen by the user |
| `ranker` | `random cells` | network that ranks the spots, or `materials` |
| `scoring` | `jaccard` | score of the lattices, or `intensity` |
| `tol` of `conventional_cell` | 0.3° | two-fold axes (direct and reciprocal directions parallel) |

## Measured patterns

`unknowncell_cor.py` (notebook `3_indexing/x13_unknown_cell_cor`) applies the same indexer to a measured `.cor` file. It uses the positions and intensities of the file and its detector geometry, or another calibrated geometry (top reflection). `index_cor()` can search several grains: each one among the spots not explained by the previous ones (`nb_grains`, `min_spots`). `spot_table()` lists the indexed spots, `materials_like()` the materials of LaueTools with the same lattice, and `stability()` how many runs on random subsets of the spots give the same lattice. A calibration error lowers the apparent symmetry.

## Limits

One grain per pattern, an accurate calibration, spots sorted by decreasing intensity, top reflection. Validated on simulated patterns, and on measured images of one copper map (the lattice of the existing `.fit` files found for 99 of 100 images, 8 to 127 spots). It has not been validated on an independent unknown material. Notebook `x12_unknown_cell_four_spots` is an interactive test on simulated patterns, and notebook `x13_unknown_cell_cor` the indexer on measured ones.
