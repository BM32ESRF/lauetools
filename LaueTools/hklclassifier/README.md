# hklclassifier: hkl of Laue spots from their gnomonic neighbourhood

Follow-up of `notebooks/LauePatternStatistics_gnomonic.ipynb`. In the gnomonic projection on the plane tangent to the
scattering vector q0 of a spot, the other spots of the same grain form a pattern that depends only on the hkl of the
spot, up to a rotation in the plane (the rotation psi of the crystal around q0). A rotation-equivariant network
classifies this neighbourhood, even when it is mixed with the spots of other grains:

* **hkl class** of the spot (signed primitive hkl modulo the proper rotations of the Laue group; `other` for
  unknown/high index/spurious spots)
* **psi**, the in-plane angle: (class, psi, q0) gives the **full orientation** from a single spot
* **same-grain probability** of each neighbour

Indexing a multi-grain pattern (`index_pattern()`): every queried spot proposes a few orientations
(top-3 classes x 2 psi peaks); each candidate gets a support = votes of the other spots having a candidate within
2 deg (symmetry-aware, KD-tree on quaternions). Repeatedly: the best supported candidate is matched with the
simulated pattern and refined (Kabsch, matching tolerances 2, 1, 0.5 deg); accepted if >= 10 spots and >= 20 % of
the simulated spots are matched; its spots are removed and the support of the remaining candidates is recomputed.

## Install

torch is only needed for `model`, `train` and `infer` (data generation is numpy only). In the LaueTools venv:

    pip install torch            # Linux wheel from PyPI bundles CUDA (NVIDIA driver >= 525 is enough)
    python -c "import torch; print(torch.cuda.is_available())"

## Workflow

1. Simulate training (and validation) data. The hkl class table (`*_families.json`) is built first from single-grain
   simulations; reuse it for the validation set:

        python -m LaueTools.hklclassifier.simulation --material Zr --out Zr_train.h5 --npatterns 20000 --workers 64 \
            --calib 100,1076,1178,0.4,0.4 --detector EIGER_4MCdTe
        python -m LaueTools.hklclassifier.simulation --material Zr --out Zr_val.h5 --npatterns 500 --seed 7 \
            --families Zr_train_families.json

   * `--calib`: nominal calibration dd (mm), xcen, ycen (pixel), xbet, xgam (deg), as 5 numbers
     (`--calib 100 1076 1178 0.4 0.4`) or one list (`--calib 100,1076,1178,0.4,0.4` or `"[100, 1076, 1178, 0.4, 0.4]"`).
     Default 100, 1076, 1178, 0.4, 0.4
   * `--detector`: CCDLabel of `dict_LaueTools.dict_CCD` (pixel size and frame dimensions). Default EIGER_4MCdTe
   * `--material`: key of dict_Materials. Default Zr
   * `--emax`: range of Emax (keV), default 21 27 (21: weak, 27: strong signal); `--emin` default 4 8
   * `--calib-sigma`: errors of the true calibration around the nominal one, default 0.3 mm, 3 px, 3 px, 0.05, 0.05 deg
   * `--lattice-range`: 12 numbers amin amax bmin bmax cmin cmax alphamin alphamax betamin betamax gammamin gammamax:
     each pattern gets random lattice parameters uniform in these ranges (+ the 0.3 % strain). Parameters equal in the
     material (a = b, ...) with equal ranges stay equal. Default: the lattice of the material
   * `--min-visible`: only spots whose neighbourhood disk (rho <= rho_max) is at least this fraction on the detector
     are queried (default 0.9): close to the frame border an empty region means nothing. They are still neighbours.

   20000 patterns (1-8 grains, max 256 query spots each) give ~4.5 M samples, ~3.5 GB.
   About 60 ms / pattern / core.

2. Train (GPU; the whole dataset is held on the GPU when possible):

        python -m LaueTools.hklclassifier.train --data Zr_train.h5 --val Zr_val.h5 --out Zr_hklnet.pt --epochs 15

   Printed after each epoch: top-1 / top-5 class accuracy, psi accuracy (within 5 deg, modulo symmetry),
   neighbour membership accuracy. The checkpoint (model + class table + geometry) is written after each epoch.

3. Use:

        from LaueTools.hklclassifier.infer import HKLClassifier
        from LaueTools.hklclassifier import DetectorGeometry
        geo = DetectorGeometry(calib=[100, 1076, 1178, 0.4, 0.4], ccdlabel='EIGER_4MCdTe')   # calibration of the data
        clf = HKLClassifier.load('Zr_hklnet.pt', geometry=geo)
        pred = clf.predict(tth, chi, emin=5, emax=23)     # per spot: pred['hkl'], pred['p_cls'], pred['psi'], ...
        spotsA = clf.best_spots(pred)     # confident low-index spots (score >= 0.4, |h|+|k|+|l| <= 10, n = 30)
        grains = clf.index_pattern(tth, chi, emin=5, emax=23, verbose=1)
        grains[0]['U'], grains[0]['matched'], grains[0]['hkl']

   `U` follows the LaueTools convention q_lab ∝ U B0 hkl (UBmatrix of `CrystalParameters.Prepare_Grain`), rotation
   only: refine strain with the usual LaueTools refinement.

4. Spots set A of the classical indexing (fast hkl recognition only):

        r = clf.spots_set_A(tth, chi, intensity, emin=5, emax=21)   # r['index'], r['hkl'], r['score'], r['time']

   or, with the model loaded once and cached (as the GUI does):

        from LaueTools.hklclassifier.proposal import propose_spots_set_A
        proposed, info = propose_spots_set_A('Zr_sCMOS_v2_hklnet.pt', tth, chi, intensity,
                                             calib=[84.539, 1056.75, 1128.13, 0.139, 0.336], ccdlabel='sCMOS')

   GUI: classical indexation board (AutoindexationGUI), row "Propose spots set A", button **HKL classifier (ML)**.
   Spots set A is filled with the most confident spots and spots set B is unchecked. First click: model loading +
   visibility mask table (4-8 s, once per geometry). **HKL query...** lists the hkl class / scores of the first spots
   (sortable table, selected spots -> spots set A).

5. Models library (`library.py`, GUI button **model...**): the model is picked automatically among the trained
   models of the material whose training geometry matches the calibration of the data (same detector, within
   1.5 mm, 20 px, 0.3 deg; then best validation top-1), else LAUETOOLS_HKLCLASSIFIER_MODEL. The models window lists
   the models of `~/.lauetools/hklclassifier_models` (or LAUETOOLS_HKLCLASSIFIER_MODELS_DIR) and of
   `hklclassifier/models`, and **Train new model** launches, for the selected material and the geometry of the
   data, the detached job `build_model.py` (class table, simulation, training: steps 1-2). The job goes on if
   LaueTools is closed; its state, epoch and metrics are in `<name>_info.json` (log `<name>.log`), the checkpoint
   `<name>_hklnet.pt` is usable after the 1st epoch. Lattice min / max (window fields, or `params['lattice_range']`):
   a model trained on a range of lattices is chosen for data whose lattice is within 2 % (1 deg) of the range. The temporary training data (~0.5 MB / pattern, ~10 GB for
   20000 patterns) go to the system temp folder (or LAUETOOLS_HKLCLASSIFIER_DATA_DIR, or the folder chosen in the
   window) and are deleted at the end. Script use:

        from LaueTools.hklclassifier import library
        info = library.find_model('Zr', calib, 'sCMOS')            # None if no matching model
        library.start_training(name, 'Zr', dict_Materials['Zr'], geometry_dict, params)   # see the docstrings

   Zr + Cr map (sCMOS, ~900 spots/image), score >= 0.4, |h|+|k|+|l| <= 10, checked against the spots of the
   grains found by index_pattern:

   | model | device | queried spots | set A spots / image | right hkl class | time / image |
   |---|---|---|---|---|---|
   | v2 (2.1 M param.) | GPU A6000 | all (~390) | 23 | 98.7 % | 22 ms |
   | v2 | GPU | 200 most intense | 19 | 98.7 % | 15 ms |
   | v2 small (widths 16 32 64 96) | GPU | all | 15 | 99.3 % | 14 ms |
   | v2 | CPU 8 threads (bf16 AMX) | all | 23 | 98.7 % | 0.9 s |
   | v2 | CPU 8 threads | 200 most intense | 19 | 98.7 % | 0.29 s |
   | v2 small | CPU 8 threads | 200 most intense | 12.5 | 99.2 % | 0.09 s |

   Speed: `predict(fast=True)` (default) uses a torch neighbour search on the device and the tabulated detector
   visibility masks (`DetectorGeometry.mask_table()`, nearest lookup on a 0.5 deg (2theta, chi) grid);
   `max_queries` + `intensity` limits the queried spots to the most intense ones (all spots remain neighbours).

## Design notes

* Encoding (`neighbourhood.py`): local frame e1 = x ^ q0 (x // ki), e2 = q0 ^ e1. Neighbour q -> rho = angle(q, q0)
  (lattice property, independent of psi), phi = azimuth. K nearest within rho_max = 16 deg, stored sparse
  (`--k-max`: 400 for dense multigrain patterns, a real spot of a ~900 spots pattern has ~260 neighbours within 16 deg).
  rho_max should not be too small: low-index spots are recognised by an empty region around them and by the
  necklaces of spots of their low-index zone axes (radial lines in the polar image) further away.
  Polar image 32 (rho) x 72 (phi, 5 deg) with bilinear splatting, + detector visibility mask, + rho coordinate.
* Network (`model.py`): circular convolutions along phi (dilations 1, 2, 4, 8), pooling along rho only => exactly
  equivariant to rotations by multiples of 5 deg (sub-bin rotations: augmentation + jitter). Invariant pooling
  (max + mean over phi) -> classes; equivariant 1x1 conv -> psi distribution (n_fold peaks for directions with a
  symmetry axis); FiLM conditioning by (2theta, chi, Emin, Emax). ~2 M parameters.
* Training data (`simulation.py`): uniform random orientations, 1-8 grains, random energy band, true calibration
  != nominal, pixel noise, strain, spurious spots, second phase grains (`--clutter-material`).
  Spot detection (`--detection intensity`, default): a spot of primitive direction p collects its harmonics in the
  band, I = sum_n |F(n p)|^2 exp(-b |n G_p|^2) S(E_n), detected with probability 1 - exp(-I scale); structure
  factor from atom positions (hcp: h+2k = 3n with l odd vanishes, not covered by the LaueTools 'no' rule of Zr),
  absorption edge of the sample (Zr K 18.0 keV), random per pattern / grain / spot scales. Fitted on the indexed
  grains of the Zr map: with uniform dropout instead, the top-1 accuracy on real spots was 35 % (79 % now).
* Labels: g and -g are different classes unless related by a 2-fold axis: their neighbourhoods are mirror images
  and the network (no mirror invariance) can distinguish them.

## Limits / TODO

* Only the top reflection geometry 'Z>0' has been tested.
* Low symmetry materials (monoclinic, triclinic) need many more classes for the same coverage (more data, larger
  `--max-classes`); multi-phase samples need one network per material (or a material head).
* The network depends on the detector geometry only through the visibility mask and the solid angle seen: retrain
  (or fine-tune) for a very different detector distance / position.
