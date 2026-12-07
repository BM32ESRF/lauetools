######################################
LaueTools |release| documentation
######################################

LaueTools analyses Laue microdiffraction data (white-beam X-ray diffraction on single grains or on maps of
grains): peak search on detector images, detector calibration, simulation, indexing, strain refinement, 2D
maps of orientation, strain and grains, depth-resolved Laue (DAXM). It is developed at the CRG-IF BM32
beamline of the ESRF and used on data of other Laue instruments as well.

* **New user**: :doc:`installation`, then :doc:`getStarted` and the quickstart notebook (:doc:`notebooks/index`).
* **Analysing a map**: :doc:`workflows` (from the raw images to grain maps, local or on a SLURM cluster).
* **Understanding a parameter or an algorithm**: :doc:`reference_manual/index` (reference manual, also as PDF).
* **Writing scripts**: :doc:`api/index` and the :doc:`api/functions` (every public function with its docstring).

.. toctree::
   :maxdepth: 2
   :caption: User guide

   intro
   installation
   getStarted
   workflows
   notebooks/index
   GUIs
   userguide/LaueTools_UserGuide

.. toctree::
   :maxdepth: 2
   :caption: Reference manual

   reference_manual/index

.. toctree::
   :maxdepth: 1
   :caption: API reference

   api/index
   api/functions

.. toctree::
   :maxdepth: 1
   :caption: More

   release_notes/index
   Tutorials
   citing

Indices
=======

* :ref:`genindex`: every function, class and method
* :ref:`modindex`: every module
* :ref:`search`
