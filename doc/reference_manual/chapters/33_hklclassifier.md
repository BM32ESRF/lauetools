# The hkl classifier

## Idea

In the gnomonic plane tangent at the scattering vector of a spot, the other spots of the same grain form a figure that depends only on the indices of the central spot, up to a rotation ψ in the plane. A network that is equivariant to this rotation recognises the class of hkl, the angle ψ and which neighbours belong to the same grain, even when the spots of other grains are mixed in. The triplet (class, ψ, **q**) is a full orientation from a *single* spot. The main use is faster: propose a few reliable low-index spots as set A.

:::fig f_hklnet

## Encoding

For a spot of direction q0 the local frame is e1 along x ^ q0 and e2 = q0 ^ e1. Each neighbour has an angular distance ρ to q0, a property of the lattice, and an azimuth φ. Neighbours within `rho_max` = 16° are placed on a polar image of 32 (ρ) × 72 (φ, 5°) with bilinear weights, with the visibility mask of the detector and a channel of ρ. A large `rho_max` is needed because low-index spots are recognised by the empty region around them *and* by the necklaces of spots of their zones farther away.

## Network

Circular convolutions along φ (dilations 1, 2, 4, 8) and pooling along ρ only, so that a rotation of the neighbourhood by a multiple of 5° rotates the feature maps. An invariant pooling over φ gives the class; an equivariant head gives the distribution of ψ. The network is conditioned (FiLM) by 2θ, χ and the energy limits. It has about 2 million parameters. A direction and its opposite are different classes unless related by a two-fold axis: their neighbourhoods are mirror images.

## Training data

Patterns are simulated with 1 to 8 random grains, a random energy band, calibration errors, pixel noise, strain, spurious spots and, if wanted, grains of a second phase. Spots are kept with a probability that depends on a kinematic intensity with harmonics, detector response and the absorption edge of the sample. This detection model is decisive: with uniform dropout instead, the accuracy of the best class on real spots was 35 %, against 79 % with it (README of the module).

| Command | Purpose |
|---|---|
| `python -m LaueTools.hklclassifier.simulation` | training and validation sets (HDF5) and the table of hkl classes |
| `python -m LaueTools.hklclassifier.train` | training; checkpoint after each epoch |
| `hklclassifier.library` | models library: choice of the model by material and geometry |
| `hklclassifier.build_model` | detached training job launched by the GUI |

A model is selected automatically when its training geometry is close to that of the data: same detector, within 1.5 mm, 20 pixels and 0.3°, then best validation accuracy. A model trained on a range of lattices is chosen for data within 2 % (1°) of the range.

## Use

```python
from LaueTools.hklclassifier.infer import HKLClassifier
from LaueTools.hklclassifier import DetectorGeometry
geo = DetectorGeometry(calib=[100, 1076, 1178, 0.4, 0.4], ccdlabel='EIGER_4MCdTe')
clf = HKLClassifier.load('Zr_hklnet.pt', geometry=geo)
r = clf.spots_set_A(tth, chi, intensity, emin=5, emax=21)     # index, hkl, score, time
grains = clf.index_pattern(tth, chi, emin=5, emax=23)         # full multi-grain indexing
```

## Decisions

| Decision | Parameter | Default | Function |
|---|---|---|---|
| spot queried at all | `min_visible`: visible fraction of its neighbourhood | 0.9 in training | `predict()` |
| spot accepted in set A | `min_score` | 0.4 | `best_spots()`, `spots_set_A()` |
| low index only | `max_index_sum` | 10 | `best_spots()` |
| index present in the LUT | `nlutmax` | 4 | `classes_in_lut()` |
| number of queried spots | `max_queries` | all | `spots_set_A()` |
| grain accepted | `min_matched`, `min_matching_rate`, `min_significance` | 10, 0.2, 6 | `index_pattern()` |
| votes | `vote_tol` | 2° | `index_pattern()` |

## Recorded performance

On a map with about 900 spots per image and a score of at least 0.4, the indices of set A spots were right for about 98.7 % of 23 spots per image, in 22 ms on a GPU and 0.29 s on 8 CPU threads with the 200 strongest spots (README of the module). Reliability is judged against the spots of the grains found by `index_pattern()`.

## LaueNN-GPU

`lauenngpu` re-implements the 1D features of LaueNN (histogram of angular distances to the neighbours) in pytorch with the same training data. On crowded patterns a 1D histogram mixes the grains: the accuracy on spots with an hkl label was 23 % (dense) and 28 % (1D CNN) for the first phase and about 1 % for the second one, against 86 % for the 2D network on the first phase. With the same-grain neighbours only (an oracle) it becomes 66 and 55 %. It is kept for comparison, not recommended on crowded polycrystals.

## Limits

Only the top reflection geometry has been tested. Low symmetry materials need many more classes. One network is needed per material, and a very different detector distance needs a new training or a fine-tuning.
