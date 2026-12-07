.. _GUIs:

##########################
Graphical user interfaces
##########################

The GUIs (wxPython) are the way to understand one pattern and to choose parameters; maps are analysed with
the notebooks. The main window (command ``lauetools``) opens the boards below.

.. figure:: reference_manual/figures/f_gui.svg
   :width: 100%

   Main GUI: boards and the files they read and write.

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - Board
     - Module
     - Use
   * - image viewer and peak search
     - :mod:`LaueTools.GUI.PeakSearchGUI`
     - display, filters, peak search and fits, ROIs, mosaic and monitor over a series of images
   * - detector calibration
     - :mod:`LaueTools.GUI.DetectorCalibration`
     - fit of distance, centre and tilts on a reference crystal; ``.det`` file
   * - automatic indexing
     - :mod:`LaueTools.GUI.AutoindexationGUI`
     - indexing of one pattern from the angles between spot pairs
   * - manual indexing
     - :mod:`LaueTools.GUI.ManualIndexFrame`
     - indexing by picked pairs of spots
   * - refinement
     - :mod:`LaueTools.GUI.PlotRefineGUI`
     - links between simulated and measured spots, fit of orientation and strain; ``.fit`` file
   * - simulation
     - :mod:`LaueTools.GUI.LaueSimulatorGUI`
     - patterns of several grains, with strain, twins, transformations
   * - materials, matrices
     - :mod:`LaueTools.GUI.MaterialsEditor`, :mod:`LaueTools.GUI.MatrixEditor`
     - lattice parameters and extinctions, orientation matrices
   * - spot shapes
     - :mod:`LaueTools.GUI.SpotShapeRotationsGUI`
     - lattice rotations and slip systems from the shapes of the spots

The chapter *Graphical interfaces* of the :doc:`reference_manual/index` describes each board.

.. toctree::
   :maxdepth: 1

   PeakSearchGUI
