# -*- coding: utf-8 -*-
"""
LaueNN on GPU (pytorch): hkl class of a Laue spot from the histogram of its angular distances to the other spots
(the LaueNN features, lauetoolsNN BM32 2022), with two networks

- 'dense':  the LaueNN dense network (3 hidden layers, ReLU, dropout 0.3, sizes of lauetoolsnn model_arch_general)
- 'cnn1d':  a 1D residual CNN along the angular distance axis (same input), then 2 fully connected layers

Both are trained on the HDF5 datasets of LaueTools.hklclassifier.simulation (those of the 2D polar CNN: same
simulated patterns, same hkl classes with 'other', same detector geometry): the angular distances rho of the
neighbours stored for the 2D CNN are exactly the LaueNN distances (angles between scattering vectors), within
rho_max (16 deg for the Cr/Zr map datasets) and for the k_max (400) nearest spots.

- features:  histograms of angular distances from (2theta, chi) or from stored rho, on the GPU   (torch)
- models:    LaueNNDense, LaueNNConv1D                                                           (torch)
- train:     python -m LaueTools.lauenngpu.train --arch dense --data Zr_train.h5 --val Zr_val.h5 --out Zr.lauenngpu.pt
- predict:   LaueNNGPU classifier (cached per process), propose_spots_set_A() (spots set A interface of
             hklclassifier.proposal: model files *.lauenngpu.pt are dispatched here)

See README.md in this folder.
"""
SUFFIX = '.lauenngpu.pt'
