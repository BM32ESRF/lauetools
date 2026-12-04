# LaueNN-GPU

hkl classification of Laue spots from LaueNN features (lauetoolsNN, BM32 2022), in pytorch on the GPU, trained on
the datasets of the 2D polar CNN (`LaueTools.hklclassifier`) so that both classifiers see the same simulated
patterns, hkl classes and detector geometry.

## Features

Per spot: histogram of the angular distances (angle between scattering vectors) to its `k_max` (400) nearest spots
within `rho_max` (16 deg), bins of 0.1 deg, normalised by the maximum. These distances are the `rho` already stored
in the hklclassifier HDF5 datasets, so no new simulation is needed. At prediction time they are computed on the GPU from
(2theta, chi), with the same neighbour selection as the training data (identical histograms, checked).

Differences from the original LaueNN: distances up to 16 deg (not 20), 400 nearest neighbours (not the first 300
spots), one model per material with an 'other' class (not one model of all the phases).

## Networks (`models.py`)

| arch | layers | parameters (Zr, 401 classes / Cr, 70) |
|---|---|---|
| `dense` | LaueNN `model_arch_general`: 3 hidden layers (n_bins, (15p + n_bins)/2, 15p), ReLU, dropout 0.3 | 4.3 M / 0.8 M |
| `cnn1d` | 2 channels (histogram, distance coordinate), 4 residual blocks (32/64/128/192, kernel 5) with avg-pool / 2 after the first 3, flatten, FC 512, GELU, dropout 0.1, FC | 2.7 M / 2.5 M |

## Training

    python -m LaueTools.lauenngpu.train --arch cnn1d --data Zr_train.h5 --val Zr_val.h5 --out Zr_cnn1d.lauenngpu.pt --epochs 6

`dense` uses the LaueNN recipe (Adam 1e-3, L2 1e-5, class-weighted cross entropy); `cnn1d` uses the 2D CNN recipe
(AdamW 2e-3, weight decay 0.05, one-cycle, label smoothing 0.05). Both use the 2D CNN augmentation (angular jitter,
random removal of neighbours). With the Cr/Zr map datasets (3 M Zr samples), one epoch takes 10 s (dense) or 40 s (cnn1d) on an A6000.

## Use

Model files `*.lauenngpu.pt` are accepted as `'proposal model'` of the `hklclassifier` spots set A
(`hklclassifier/proposal.py` dispatches them here), and by `indexing_benchmark.predict_files()` /
`indexing_pairs_refine.index_map()`.

## Result on a Cr/Zr map (crowded multi-grain patterns, 2-8 grains + 2-8 grains of the other phase)

The validation accuracy on the spots with an hkl label is 23 % (dense) and 28 % (cnn1d) for Zr, and about 1 % for Cr,
against 86 % for the 2D CNN on Zr. With the histograms of the same-grain neighbours only (an oracle), it becomes 66 % (Zr)
and 55 % (Cr): a Cr spot has about 4 neighbours of its own grain among about 120 within 16 deg. A histogram of
distances mixes the grains; the 2D (rho, phi) neighbourhood keeps the zone-axis geometry of each grain.
