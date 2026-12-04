# Depth of a grain from the intensities of its spots

## Principle

One pattern has no wire, but its spots have different energies and exit paths. The attenuation of a spot grows with the depth of the grain, faster for low energies and for grazing exit, and jumps at the absorption edges of the material (a factor 6.6 at the Zr K edge, 18.0 keV). The relative intensities of the spots of *one* grain therefore tell its depth; the absolute intensity tells how much of the beam crosses it.

## Model

The intensity of a spot k of a grain occupying the depths z1 to z2 is a sum over the harmonics n of its prime indices:

$$I_k = \sum_n S(E_n) \; Q_n \; T_n \; A_n(z_1, z_2)$$

$$Q_n = \frac{ |F_{n \cdot hkl}|^2 \, \lambda_n^4 }{ \sin^2\theta } \; P , \qquad T_n = \exp ( - G_k \, \mu_{coat}(E_n) \, t_{coat} )$$

$$G_k = \frac{1}{\sin(tilt)} + \frac{1}{\cos(exit_k)} , \qquad a_n = G_k \, \mu(E_n)$$

$$A_n = \frac{ \exp ( -a_n (z_1 - z_i) ) \, ( 1 - \exp ( -a_n (z_2 - z_1) ) ) }{ a_n \, \sin(tilt) }$$

where S is the spectrum times detector efficiency and air absorption (common to all grains, ln S piecewise linear on knots), P the polarisation factor, F the structure factor with Debye-Waller factor (and, when asked, anomalous scattering), z_i the depth of the interface with the coating and t_coat its thickness. The harmonics matter: a spot whose first order is below the edge can be dominated by its second harmonic above it. No extinction is included.

:::fig f_intensity

## Calibration

**With known depths** (`calibrate()`): the depths come from DAXM (`ground_truth()`: voxel map, or the depth segments of the spots). The spectrum and the coating thickness are fitted by robust least squares (soft L1) on ln I. Penalties on the second differences of ln S (`smooth`) keep knots with few spots on the trend.

**Detection limit** (`calibrate_detection()`): the probability that a spot of model intensity I is detected is fitted on indexed and missing spots,

$$P_{det} = (1 - \varepsilon) \; \Phi \left( \frac{ \ln I - \ln T }{ w } \right)$$

**Without known depths** (`self_calibrate()`): alternately, (1) depths of all the patterns with a free scale each, (2) correction of the spectrum on coarse knots (none at the absorption edge, so that the depth signal stays in μ(E)) around a prior spectrum, and the coating, with a free scale per pattern. The attenuation coefficients of the tables fix the depth scale. The harmonics should include the anomalous scattering, whose dip at the edge is not in a smooth spectrum.

## Inference

`infer()` evaluates the model on a grid of z1 (0.5 µm steps to 90 µm) and thicknesses (36 values from 0.5 to 60 µm, geometric), for each pattern:

| Mode | Misfit | Gives |
|---|---|---|
| `abs` | Huber on ln I, calibrated scale | depth and thickness, needs a known flux |
| `rel` | same, scale free (median of the residuals) | depth mainly; robust to flux and partial illumination |
| `cens` | Huber for detected spots, plus the likelihood of the *missing* spots | a grain assumed too shallow would show spots that are missing |

`depth_lo_{mode}`, `depth_hi_{mode}`: range of the centres of the grid points close to the minimum; they are indicative, not confidence intervals.

## Decisions

| Parameter | Default | Role |
|---|---|---|
| `min_spots` | 15 | patterns with fewer usable spots are not inferred |
| `delta` | 0.5 | Huber threshold in ln I |
| `f_scale`, `smooth` | 0.5, 3.0 | calibration |
| `max_coating` | 40 µm | upper bound of the coating |
| `interface` | 0 | depth of the top of the material |
| `fit_mu_scale` | false | a factor on μ: a value far from 1 is not physical, off by default |
| `tolerance`, `gap_margin`, `border` (`missing_spots`) | 2.5, 4, 8 pixels | what counts as missing |
| `emin`, `emax` (harmonics) | 5, 27 keV | |
| `thickness` (`inferred_observations`) | 2 µm | segment length used for the 3D map; the inferred thicknesses are poorly determined without a calibrated scale |

## Validation

`cross_validate()` calibrates on all but one block of grid columns and infers on that block: no pattern serves its own calibration. `scores()` gives the mean absolute error, the median error, the bias, the Spearman correlation and the fractions within 2 and 5 µm, together with a **baseline**: the median depth of all patterns. An inference is useful only if it beats this baseline.

> **What must be stated with a result.** Number of patterns, depth range, calibration mode (DAXM or self), the mode of the inference, and the baseline. The model assumes the kinematic theory, a flat surface, and a uniform coating. The truth itself is the DAXM map, with its own error.

## 3D microstructure from inference

`map_patterns()` reads the grains of a 2D map; `inferred_observations()` turns each inferred depth into a segment along the beam at its map point; `reconstruct()` groups them into 3D grains and voxels (the functions of `grains3d`). A 2D map becomes an approximate 3D microstructure without a single wire scan. `match_to_reference()` and `plot_grains_polyhedra()` compare with a DAXM reference and draw the grains.

Deep grains are under-represented (their spots are not detected), depths are uncertain by micrometres, and convex envelopes overestimate concave grains.

# Completing grains and stacking them in 3D

## Principle

A 2D map sees, at each point, all the grains crossed by the inclined beam: it is the projection, along the beam, of a 3D microstructure. `grain_stacking` completes each grain over the whole map, measures a depth of each grain, then fits convex grains to all the footprints at once.

:::fig f_complete

## Completion

`complete_grains()` tests and refines each grain of a segmentation on *all* images, from its own matrices (no search). `load_map_grains()` accepts a matrix if it has at least `min_nb_indexed` spots (10), a pixel deviation at most `max_pixdev` (2.5) and a misorientation to the reference of the grain at most `max_misorientation` (`auto`: the largest misorientation of the grain before completion + 0.5°). Two grains whose matrices at the same image are closer than `duplicate_angle` (0.25°) are the same.

> If the map was processed by the grain-cluster refinement, its folders are read directly (`refined_grains_folder()`) and the acceptance of `MAP_GRAINS_ACCEPTANCE` is used.

## Two independent depths

**Spectral depth** (`fit_spectral_depth()`): for each grain g at point p,

$$\ln I_k = \ln \left( \frac{ |F|^2 \lambda^4 P }{ \sin^2\theta } \right) + s(E_k) + b_{gp} - G_k \, z$$

with a spectrum s common to all grains, a free scale b for each grain and point, and the depth z; robust weights (`huber`), `n_iter` iterations. The absolute offset is degenerate with the spectrum: the depth is relative.

**Survival depth** (`survival_depth()`): fraction of the expected spots found, per energy bin. It uses the *presence* of the spots only, hence insensitive to extinction, structure factors and harmonics:

$$r_{gb} = c_b \, \exp ( - G_{gb} \, z_g )$$

with c_b the detection probability at zero depth, common to all grains. `plot_depth_ranking()` compares the two and gives their Spearman correlation.

Spots dominated by their harmonics are excluded (`reflections = 'strong'`, rock salt: all odd hkl).

## Stacking

A grain at depth z is seen upstream by z / tan(tilt). Each grain is the cell of a power (Laguerre) diagram intersected with a ball: centre (u, v, z), weight w, radius R. A cell is always convex. `fit_stacking()` minimises, by coordinate descent with decreasing steps,

$$L = \mathrm{mean} ( 1 - IoU_g ) + \lambda \; D( z_g , z_g^{spectral} )$$

| Parameter | Default | Role |
|---|---|---|
| `lam_depth` | 1 | weight of the depth term; 0 or `z_rel = None`: footprints only |
| `z_sigma` | 5 µm | uncertainty of the depths |
| `n_sweeps`, `steps` | 25; 4, 2, 1, 0.5 × step | descent |
| `beam_axis`, `beam_sign` | geometry | checked by `estimate_beam_sign()` on overlapping grains |
| `depth_max` | geometry | deeper grains are not seen |

Results: `depth_slice()`, `stack_at()` (grains crossed by the beam entering at a point, with depth intervals), `top_grain_map()`, `stacking_table()`. `synthetic_stacking()` makes a known microstructure to test the whole chain on the geometry of the data: run it before trusting a result. Depths are approximate: kinematic intensities, attenuation tables, convex grains.

# Intensities of compounds and depth of a twin boundary

## Crystals with several elements

`compound_intensity.py` extends the intensity model to cells with several elements, with the same terms as above: harmonics, spectrum S(E) of BM32 (detector, air), |F|² λ⁴ / sin²θ, polarisation and absorption along the inclined beam over the depths [z1, z2]. The structure factor is computed from the atoms of the cell (Cromer-Mann form factors, isotropic Debye-Waller); anomalous scattering and extinction are neglected. Attenuation tables come from `Daxm/material/data`; an element without a table takes that of its neighbour in the periodic table, scaled, with its own K edge (about 10 % error, edge energies exact). `ni2mnga_5m_atoms()` builds the 40 atoms of the 5M cell of the NiMnGa martensite from the austenite with a sinusoidal shuffle; the main reflections do not depend on the modulation, the satellites do. `calibrate_spectrum()` fits the spectrum on measured patterns.

## Depth of the boundary between two variants (prototype)

`twin_depth.py` estimates the depth of the interface between two variants seen in one pattern, from the intensities of their own spots. It is a differential method: far from the boundary, each variant fills the whole probed depth, and its patterns there give a *measured* reference intensity of each of its spots. At a point of the boundary the beam crosses the top variant down to the depth z of the interface, then the bottom one. For spot k with harmonics h,

$$\ln I_k^{top} - \ln I_k^{ref} = s + \ln \sum_h w_{kh} \left(1 - e^{-a_{kh} z}\right), \qquad \ln I_k^{bottom} - \ln I_k^{ref} = s + \ln \sum_h w_{kh} \, e^{-a_{kh} z}$$

with $a_{kh} = \mu(E_{kh}) (1/\sin(tilt) + 1/\cos(exit_k))$, w the fraction of each harmonic in the reference, and s a free scale. Structure factors, spectrum, polarisation and detector efficiency cancel: only the attenuation of the crystal and the exit geometry are needed. Spots not detected count through their detection probability. `fit_plane()` gives the 3D plane of a planar boundary from the depths along its trace on a map. Tested on simulated maps only.
