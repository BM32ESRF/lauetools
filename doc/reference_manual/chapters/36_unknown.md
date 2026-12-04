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
| `tol` of `conventional_cell` | 0.3° | two-fold axes (direct and reciprocal directions parallel) |

## Limits

One grain per pattern, an accurate calibration, spots sorted by decreasing intensity, top reflection. Validated on simulated patterns, and on measured images of one copper map (the lattice of the existing `.fit` files found for 99 of 100 images, 8 to 127 spots). It has not been validated on an independent unknown material. Notebook `12_unknown_cell_four_spots` is an interactive test.
