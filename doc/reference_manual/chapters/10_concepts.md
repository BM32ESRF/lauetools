# Concepts

## Geometry of a Laue pattern

The incident and scattered wave vectors have the same length, 1/λ = E / 12.398, with the energy *E* in keV and the wavelength in angstrom. The scattering vector is

$$\mathbf{q} = \mathbf{k}_f - \mathbf{k}_i , \qquad |\mathbf{q}| = \frac{2 \sin\theta}{\lambda}$$

A spot exists when **q** is a node of the reciprocal lattice. All the nodes *n* (*hkl*) of one direction give the same spot at energies *n* E1: they are the *harmonics* of the spot. Only the direction of **q** is measured. This has three consequences used everywhere in LaueTools:

- angles between scattering vectors are invariant under rotation of the crystal: they identify pairs of reflections;
- in the gnomonic projection the spots of a zone axis are aligned;
- the size of the cell is not measured; its shape is.

The scattering angles are 2θ (between the incident and the scattered beams) and χ (azimuth around the beam, 0 in the vertical plane). The unit scattering vector in the LaueTools frame (x along the beam) is, as implemented in `indexingAnglesLUT._unit_q()`,

$$\hat{\mathbf{q}} = ( -\sin\theta , \ \cos\theta \, \sin\chi , \ \cos\theta \, \cos\chi )$$

## Frames

LaueTools has several frames; mixing them is the most frequent error of scripts.

| Frame | Axes | Used in |
|---|---|---|
| LT, LaueTools laboratory frame | x along the incident beam, z up towards the detector, y = z ^ x | `.fit` files (`UB`), `.cor` angles, indexing |
| LT2 | y along the incident beam, z up, x = y ^ z | `LaueGeometry.py`, wires geometry of DAXM |
| crystal, `B0` frame | x along a\*, y in the (a\*, b\*) plane, z along c | `UB`, IPF maps |
| direct crystal frame | x along a, z along c\* | crystal-frame strain of `.fit` files |
| sample2 | Z normal to the surface, X in the plane of the beam and Z, tilted by 40° from the beam, Y = y of LT | sample-frame strain and stress |
| motors | `xech = -Y sample`, `yech = X sample`, `zech = Z sample` at BM32 | maps, core sampling |
| DAXM 3D | X across the beam, Y along the projection of the beam, Z depth | `Daxm/grains3d` (`BEAM_AXIS = 'Y'`) |

In LT2 the scattered and incident unit vectors are

$$\mathbf{u}_f = ( -\sin 2\theta \, \sin\chi , \ \cos 2\theta , \ \sin 2\theta \, \cos\chi ), \qquad \mathbf{u}_i = (0, 1, 0)$$

## Detector calibration

Five parameters describe the detector: `dd` (mm), `xcen`, `ycen` (pixel), `xbet`, `xgam` (degrees), completed by the detector label `CCDLabel` (pixel size, frame, saturation, file format) and `kf_direction`. They are refined on the pattern of a strain-free reference crystal, usually germanium. A calibration holds for one detector position and one source position: a source displaced along the beam, in depth or in height, shifts the spots. For DAXM this shift is corrected for each spot (`WireGeometry.scattering_angles()` and the `detector_offset`).

Pixel positions start at (1, 1) in peak lists and calibrations (`position_definition: 1`), at (0, 0) in image arrays and ROI centres.

## Crystal, orientation, B0 and UB

A material is `[key, [a, b, c, alpha, beta, gamma], extinction]`, in `dict_Materials` or in `materials.yaml`. `B0` is the upper triangular matrix whose columns are the reciprocal vectors of the reference cell (`CrystalParameters.calc_B_RR()`). The orientation matrix follows

$$\mathbf{q} = \mathbf{UB} \; \mathbf{B}_0 \; (h, k, l)^T$$

`UB` is a pure rotation for an unstrained crystal; after refinement it contains rotation and distortion. Two matrices `UB` and `UB.S`, with S a proper rotation of the lattice expressed in the orthonormal frame, describe the same crystal with another choice of indices. The rotations of the lattice are

$$\mathbf{S} = \mathbf{B}_0 \, \mathbf{M} \, \mathbf{B}_0^{-1}$$

with M an integer matrix that maps the reciprocal lattice onto itself, such that S is a rotation. `orientationclustering.lattice_rotations()` enumerates them: 24 for cubic, 12 for hexagonal, 8 for tetragonal, 4 for orthorhombic, 2 for monoclinic lattices.

> **Pitfall.** Two settings of a hexagonal grain related by a two-fold axis perpendicular to *c* are the same crystal. They look like a misorientation of 30° about *c* if the operators are incomplete. Use `symmetry: auto`.

## Deviatoric strain

The refinement gives a matrix `UB` whose product with `B0` defines a strained reciprocal cell. With the direct basis matrices of the strained and reference cells,

$$\mathbf{T} = \mathbf{A}_{s} \, \mathbf{A}_{0}^{-1} , \qquad \epsilon = \frac{1}{2} (\mathbf{T} + \mathbf{T}^T) - \mathbf{I} , \qquad \epsilon^{dev} = \epsilon - \frac{1}{3} \mathrm{tr}(\epsilon) \, \mathbf{I}$$

(`CrystalParameters.compute_deviatoricstrain()`). The equivalent von Mises strain is

$$\epsilon_{eq} = \sqrt{ \frac{2}{3} \; \epsilon^{dev} : \epsilon^{dev} }$$

`.fit` files give strains in units of 10⁻³. `new lattice parameters` keep *a* at its reference value: only the ratios and the angles are measured. The *full* strain and the stress are computed under the hypothesis that the stress normal to the surface is zero (`stress_zz = 0`). This is a model, valid near a free surface; it is not valid deep in the bulk, under a coating, near a crack, or in DAXM data at depth.

## Gnomonic projection, zones

The gnomonic projection maps each direction **q** to the plane tangent to the unit sphere at a reference direction. A great circle becomes a straight line, so the spots of a zone axis are aligned. Low-index spots lie at the intersection of many lines and are surrounded by an empty region: the lower the indices, the larger the distance to the nearest spots. Both properties are used without any lattice parameter by `spotsproposal` and `unknowncell`, and they are what the hkl classifier learns.

## Matching rate

For a candidate matrix, the spots are simulated up to an energy `emax`; the matching rate is the percentage of simulated spots that have an experimental spot closer than a tolerance angle:

$$R = 100 \; \frac{N_{matched}}{N_{simulated}}$$

It depends on `emax` (more simulated spots at higher energy, some of them too weak to be observed), on the tolerance, and on the number of spots of the pattern: on a dense pattern a random orientation matches many spots by chance. `HKLClassifier.chance_rate()` measures this rate r0 and the significance of a match is

$$s = \frac{N_{matched} - r_0 N_{sim}}{\sqrt{ r_0 (1 - r_0) N_{sim}}}$$

## Energy range

> **BM32 rule.** Simulations and indexings never use energies above 27 keV, the experimental end of the spectrum. Indexing is made with 20 keV or so: weak high-energy spots are missing when the exposure is short. `e_max_MR` (candidates and first refinement step) stays below `e_max` (final steps).

## Depth

In DAXM the source position along the beam is `ybeam` (µm, positive downstream, 0 at the reference of the wires calibration), and the depth below the surface is

$$z = y_{beam} \, \sin(\mathrm{tilt})$$

The intensity of a reflection scattered at depth z is attenuated on the way in and out,

$$A = \exp \left[ - \mu(E) \, z \left( \frac{1}{\sin(\mathrm{tilt})} + \frac{1}{\cos(\mathrm{exit})} \right) \right]$$

with exit the angle between the scattered beam and the surface normal. The dependence on E and on the exit path makes the set of intensities of a grain a measure of its depth: this is the basis of `grain_stacking.fit_spectral_depth()` and of `Daxm/intensity_depth`.
