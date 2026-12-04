# -*- coding: utf-8 -*-
"""
hkl recognition of Laue spots by a rotation-equivariant classifier of their gnomonic neighbourhood

- symmetry:      hkl classes (Laue group proper rotations), in-plane angle psi, orientation from (class, psi, q)
- neighbourhood: sparse polar encoding of the neighbourhood of spots, detector visibility mask   (numpy)
- simulation:    randomized multi-grain training patterns -> HDF5 dataset                         (numpy)
- model:         SO(2)-equivariant polar CNN (hkl class, psi, same-grain neighbours)              (pytorch)
- train:         training loop                                                                     (pytorch)
- infer:         HKLClassifier: prediction, orientation candidates, voting, multi-grain indexing   (pytorch)

See README.md in this folder. torch is only needed by model, train and infer.
"""
from .neighbourhood import DetectorGeometry, NeighbourhoodConfig, encode_pattern
from .symmetry import HKLFamilies
