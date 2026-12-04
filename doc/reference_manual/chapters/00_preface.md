# Preface

## Purpose and scope

This manual describes LaueTools 3.3.0 (December 2026), distributed under the CeCILL-B licence: the concepts, the conventions, the modules, the notebooks, the graphical interfaces, the workflows and the parameters that take decisions in them. It covers with most detail what is new in 2026:

- indexing: choice of the spots from which the orientation is searched, recognition of the Miller indices by a neural network, indexing from pairs of predicted indices, sequences of materials, indexing guided by the neighbouring map points, single pattern of an unknown cell;
- post-processing of maps and segmentation into grains, with the exact rotations of every crystal system;
- refinement of every grain-cluster on all the images of a map, with robust rejection of suspicious spots;
- several grains of a known material in one pattern (twins, variants, grains sharing spots), found without removing spots and refined on their own spots;
- quick DAXM: depth of the Laue spots without reconstruction of the images, grids of wire scans, 3D grains, and a 3D microstructure without indexing;
- reconstruction of the scattered intensity as a function of depth around each spot;
- inference of the depth of a grain from the intensities of its spots in one pattern, and 3D microstructures built with it; intensities of compounds and depth of a twin boundary.

## How to read it

A new user reads Part I, then the chapter of the workflow of interest, then the notebook named in that chapter. A user who wants to know why a spot, a grain or a map point was kept or rejected goes to the chapter *Where decisions are taken*, which gives for each decision the parameter, its default, the function that applies it and the effect of a change. A developer reads *Map of the modules* and the function catalogue.

Names in `this font` are written exactly as in the code, in the YAML files and in the notebooks. Flowcharts use the same code everywhere: blue parallelograms are inputs, green ones outputs, purple cylinders files, yellow diamonds decisions with the names of their parameters, grey boxes processing steps.

## How this manual was made, and what was checked

The chapters were written from the source code of the working tree with the assistance of an AI system (Claude, Anthropic), under the responsibility of the LaueTools maintainer. The module map, the parameter tables with the place where each parameter is used, the default values, the notebook settings, the function catalogue and the provenance table are extracted from the source by `doc/reference_manual/build_manual.py`, so they can be regenerated after any change of the code. The chapters on the graphical interfaces, the practical guide, the reliability and the uncertainties are those of the LaueTools user guide (written for version 3.2.22).

> **Status of this version.** Manual of release 3.3.0, to be reviewed by the authors. Performance figures are those recorded in the docstrings and release notes by the developers at the date given there; they were not measured again for this manual. They come from real experiments, whose names were removed. The program was not run to produce this manual. Changes of behaviour in 3.3.0: CeCILL-B licence; faster strain refinement by default (`LAUETOOLS_FAST_STRAIN_FIT=0` restores the former fit); `.fit` files of previous analyses protected; `elasticity.py` removed; no trained model of the hkl classifier is shipped (train one for your material and detector).

# Introduction

## Laue microdiffraction in one page

A polychromatic X-ray beam, focused to about one micrometre or less, hits a crystalline sample. Each crystal in the path of the beam selects, for each of its reciprocal lattice vectors, the wavelength that satisfies the Bragg law, and sends a spot to the detector. One image therefore contains the Laue patterns of all the grains crossed by the beam. The position of a spot gives the *direction* of its scattering vector, not its length: the orientation of each grain and the shape of its unit cell (five parameters out of six) are measured; the volume of the cell is not.

At BM32 the beam contains photons from about 5 to 27 keV, the sample surface is inclined by 40° to the beam, and the detector is above the sample (top reflection, `kf_direction = 'Z>0'`). Mapping the sample gives one pattern per point. Scanning an absorbing wire between the sample and the detector (differential aperture X-ray microscopy, DAXM) tells where along the beam each spot comes from.

## The chain of analysis

1. **Peak search**: images to lists of spots (`.dat`), then angles (`.cor`) with the detector calibration (`.det`).
2. **Indexing**: which spots belong to which grain, with which Miller indices (*hkl*); a first orientation matrix `UB`.
3. **Refinement**: orientation and deviatoric strain by least squares on pixel positions; results in `.fit` files.
4. **Post-processing**: maps of quality, orientation, strain, lattice parameters; filters.
5. **Segmentation**: grains from the orientations of neighbouring points; then refinement of each grain wherever it is seen.
6. **Depth**: wire scans, spectral absorption, or both.

:::fig f_global

## What is new in version 3.3

| Subject | New capability | Main module | Chapter |
|---|---|---|---|
| Indexing | hkl of spots recognised from their gnomonic neighbourhood by a rotation-equivariant network; spots set A from it | `hklclassifier` | The hkl classifier |
| Indexing | orientations from pairs of predicted hkl, refined, completed by a set A step; whole maps on GPU nodes | `indexing_pairs_refine` | Pairs, then refine |
| Indexing | spots set A from zone lines and empty neighbourhood, no lattice parameter | `spotsproposal`, `unknowncell` | Choosing the central spots |
| Indexing | unknown cell from one pattern (four spots), intensity-aware score, measured `.cor` files | `unknowncell`, `unknowncell_score`, `unknowncell_cor` | Unknown cell |
| Indexing | sequences of materials with limits per material | `indexing_sequence` | Sequences |
| Indexing | matching rates of many matrices at once on the GPU, vectorised candidate matrices | `matchingrate_gpu`, `indexingAnglesLUT` | Matching rate |
| Refinement | residues (dx, dy) with smooth Jacobian | `FitOrient` | Strain refinement |
| Segmentation | exact rotations of any lattice | `orientationclustering` | Segmentation |
| Segmentation | each grain-cluster refined on all the images | `cluster_strain_refinement` | Grain-cluster refinement |
| Segmentation | several grains per pattern without spot removal, pseudo-symmetric settings, exclusive refinement; simulated test | `multigrain`, `multigrain_sim` | Several grains of a known material in one pattern |
| Strain | spot choice, analytic four-spot strain, least median of squares with reclassification | `spot_selection`, `lmeds_gpu` | Spot selection |
| Depth | quick DAXM checks and grids | `Daxm/quickdaxm`, `daxm_workflow` | Quick DAXM |
| Depth | 3D grains, voxels, browsers | `Daxm/grains3d` | Grids and 3D grains |
| Depth | 3D microstructure of spot clusters without indexing | `Daxm/spotclusters` | Spot clusters |
| Depth | reconstruction around the spots | `Daxm/daxmrec` | Depth reconstruction |
| Depth | depth of a grain from its spot intensities, calibrated or self-calibrated | `Daxm/intensity_depth` | Depth from intensities |
| Depth | completed grains, spectral and survival depths, convex 3D stacking | `grain_stacking` | Completing and stacking |
| Depth | intensities of compounds; depth of a twin boundary (prototype) | `compound_intensity`, `twin_depth` | Intensities of compounds |
| Depth | core samplings compared with maps | `Daxm/coresampling` | Core sampling |
| Shapes | lattice rotations and slip systems from spot shapes | `spotshape_rotations` | Spot shapes |
| Workflow | start from the table of scans, settings checks, reports | `map_workflow`, `reports` | Configuration; Running |
