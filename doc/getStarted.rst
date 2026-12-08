###############
Getting started
###############

Commands
========

``pip install lauetools`` installs these commands:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Command
     - What it starts
   * - ``lauetools``
     - main GUI: open images and peak lists, calibrate the detector, index and refine, simulate
   * - ``lauetools-copy``, ``lauetools-copy-gui``
     - copy the notebooks, tutorials, scripts and example images to a folder
   * - ``lauetools-materials``, ``lauetools-copy-materials``, ``lauetools-add-material``
     - edit, copy or extend the list of materials (``materials.yaml``)
   * - ``lauetools-export-notebook``
     - export a notebook run to HTML or PDF
   * - ``plotmeshGUI``, ``show2DmapGUI``
     - viewers of hdf5 scan files and of mosaic / monitor results
   * - ``peaksearch``, ``indexrefine``, ``buildsummary``, ``plotmap``, ``mapanalyzer``
     - batch GUIs of the ``FileSeries`` folder (former way to analyse maps; the notebooks replace them)
   * - ``daxmgui``
     - GUI of depth-resolved Laue microdiffraction (DAXM)

A GUI can also be started from Python: ``python -m LaueTools.GUI.mainGUI``, or ``start()`` of its module.

First analysis of a map
=======================

1. Copy the notebooks: ``lauetools-copy -d my_folder``.
2. Open ``notebooks/0_quickstart/laue_maps_quickstart.ipynb`` in Jupyter and fill in the settings cell
   (experiment folder, material, calibration file).
3. Run the cells: choice of the map, peak search, indexing, maps of quality and orientation, grains.

The other notebooks (:doc:`notebooks/index`) expose all the parameters of each step; :doc:`workflows`
explains how the steps fit together.

LaueTools as a library
======================

Every module can be imported; the usual aliases are kept in the code and in the notebooks:

.. code-block:: python

    from LaueTools import IOimagefile as IOimage, readmccd as RMCCD, IOLaueTools as IOLT

    image, dims, _ = IOimage.readCCDimage('myimage.tif', CCDLabel='sCMOS')       # 2D array of intensities
    peaklist, _, _ = RMCCD.PeakSearch('myimage.tif', CCDLabel='sCMOS',
                                      IntensityThreshold=500, PixelNearRadius=10)  # one row per peak
    fit = IOLT.readfitfile_multigrains('myimage_g0.fit', readmore=True)           # results of indexing

Batch modules (:mod:`~LaueTools.peaksearch_batch`, :mod:`~LaueTools.indexing_batch`, ...) work on whole
folders from a YAML configuration; see :doc:`workflows`. Every function is documented in :doc:`api/index`.
