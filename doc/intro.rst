############
Introduction
############

LaueTools is a Python package for the analysis of Laue microdiffraction patterns, from one image to maps of
several 10 000 images, recorded at the CRG-IF BM32 beamline of the ESRF or on other Laue instruments.

What it does
============

* **Peak search** on detector images (sCMOS, MarCCD, Eiger, Pilatus, ...; ``.tif``, ``.mccd``, ``.h5``) with
  background removal, 2D fits of the peaks, exclusion of gaps, hot pixels and substrate spots.
* **Detector calibration** on a reference crystal (distance, centre, two tilts) and **simulation** of Laue
  patterns of one or several grains, of any structure and strain.
* **Indexing** from scratch (look-up table of angles between spot pairs), from known orientations, from the
  neighbours in a map, by the "pairs, then refine" strategy, with a neural hkl classifier, or for an unknown
  cell; sequences for substrate + film or several materials.
* **Refinement** of the orientation and of the deviatoric strain (or of the full lattice with an energy),
  with rejection of suspicious spots and refinement of a grain on all the images where it appears.
* **Maps**: quality, inverse pole figure colours, misorientation, segmentation into grains, pole figures,
  several grains per pattern, grain imaging without indexing, lattice rotations from spot shapes.
* **Depth**: depth-resolved Laue microdiffraction with a scanning wire (DAXM), depth from the intensities of
  the spots, stacks of 2D maps into 3D microstructures.

How to use it
=============

* **Notebooks** (:doc:`notebooks/index`): one folder per task, with a YAML configuration template; they run
  the steps here or on a SLURM cluster and show the figures. This is the way to analyse maps.
* **Graphical interfaces** (:doc:`GUIs`): to look at one image, choose the peak search parameters, calibrate
  the detector, index a pattern by hand, simulate patterns.
* **Library**: every module can be imported in your scripts (:doc:`api/index`).

Developers
==========

The code is on GitHub (https://github.com/BM32ESRF/lauetools). Contributions are welcome: bug reports, issues
and pull requests. Docstrings are the documentation of the API: a new public function comes with one.
