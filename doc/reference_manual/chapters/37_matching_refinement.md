# Matching rate and strain refinement

## Matching rate on the GPU

`matchingrate_gpu.MatchingRateGPU` evaluates all the matrices of a batch in one call. The hkl are a fixed superset (|q| ≤ 2/λmin, absences applied) common to all matrices; the nearest experimental spot of each simulated spot is found by chunks. It gives the same counts as `matchingrate.Angular_residues_np()`, with Euclidean distances in (θ, χ) in fast mode. Only `kf_direction = 'Z>0'` is implemented. Device: `LAUETOOLS_MR_DEVICE` (`auto`, `cuda`, `cpu`); `set_matching_rate_device()`.

## The eight parameter fit

The refinement adjusts five parameters of cell shape (b/a, c/a and three shears) and three small rotations, on the pixel positions of the indexed spots. The trial matrix is

$$\mathbf{UB} = \mathbf{R}_3 \, \mathbf{R}_2 \, \mathbf{R}_1 \; \mathbf{UB}_{init} \; \mathbf{V}$$

with V upper triangular, unit first element and the five free parameters (`FitOrient._strain_orient_matrix()`).

The historical residues are the distances between measured and calculated positions. They have a singular derivative at zero distance, so that the least squares needs thousands of evaluations. The present residues are the components (dx, dy), weighted if `UseIntensityWeights`: same objective function, smooth derivative, about 40 evaluations instead of about 3000 as recorded in the source. The environment variable `LAUETOOLS_FAST_STRAIN_FIT=0` restores the former method.

Notes on the fit:

- at least five spots are needed; below about 15 the strain is poorly determined;
- the source depth is a crude correction along the pixel Y direction (40° tilt, tilts of the detector neglected);
- the calibration is not refined with the strain: its error biases all grains of a map in the same way.

## Results of a refinement

`.fit` files contain the spots with hkl, residual `pixDev` and energy; `UB`, `B0`, `UBB0`, Euler angles; deviatoric strain in the crystal and sample frames, equivalent strain, new lattice parameters; hydrostatic, full strain and stress under the assumption σzz = 0 when the elastic constants are known (`dict_Stiffness`, now with Cr).

For cubic crystals the matrix is rewritten in the setting of lowest Euler angles (`choose_UB_MinEulerepresentative`) when it was found from scratch. The crystal-frame quantities of such a file are in the axes of another setting than the matrix: use `orientationclustering.matrix_properties()`, which resolves it.
