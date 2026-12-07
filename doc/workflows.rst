.. _workflows:

Workflows
=========

A Laue map is a set of detector images taken while the sample is scanned under the micro-beam. LaueTools
turns them into maps of orientation, strain and grains, then into 3D microstructures when depth information
is available. Each step is a module of the *batch* layer driven by a YAML configuration file; the *workflow*
layer chains the steps for every map of an experiment; the notebooks set the parameters and show the figures.

.. figure:: reference_manual/figures/f_global.svg
   :width: 100%

   Global data flow, from detector images to grain maps and 3D microstructures.

Steps of a map
--------------

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - Step
     - Module (alias)
     - Input → output
   * - list the maps of an experiment
     - :mod:`~LaueTools.map_workflow` (``MW``)
     - BLISS log / hdf5 file → table of the scans, configuration files ``configs/*.yaml``
   * - detector calibration
     - GUI ``lauetools`` (calibration board)
     - image of a reference crystal → ``.det`` file (distance, centre, tilts)
   * - peak search
     - :mod:`~LaueTools.peaksearch_batch` (``PB``)
     - images → ``.dat`` (pixels) and ``.cor`` (2θ, χ) files
   * - indexing and refinement
     - :mod:`~LaueTools.indexing_batch` (``IB``), :mod:`~LaueTools.indexing_sequence`,
       :mod:`~LaueTools.indexing_pairs_refine`, :mod:`~LaueTools.indexing_neighbours`
     - ``.cor`` → ``.fit`` files (orientation matrix, deviatoric strain, indexed spots), one per grain
   * - maps, segmentation
     - :mod:`~LaueTools.orientationclustering`, :mod:`~LaueTools.ipfmap`
     - ``.fit`` → maps of quality, orientation (IPF), misorientation, grains
   * - grain-cluster refinement (stage 2)
     - :mod:`~LaueTools.cluster_strain_refinement` (``CSR``), :mod:`~LaueTools.spot_selection`,
       :mod:`~LaueTools.multigrain`
     - grains of the map → strain refined on all the images, suspicious spots rejected
   * - grain imaging without indexing
     - :mod:`~LaueTools.grainimaging`, :mod:`~LaueTools.grain_stacking`
     - images → spot-intensity maps, grain shapes, 3D stacks
   * - depth (DAXM)
     - :mod:`~LaueTools.daxm_workflow`, ``LaueTools.Daxm``
     - wire scans → depth of the spots, 3D grains
   * - reports
     - :mod:`~LaueTools.reports`
     - results on disk → PDF with the figures of each step

Folders
-------

Results are written next to the images, ``RAW_DATA`` being replaced by ``PROCESSED_DATA`` (``RAW_DATA`` is
only read)::

    PROCESSED_DATA/{sample}/{dataset}/scan0001/configs/                peaksearch.yaml, indexing.yaml
                                              /corfiles/               .cor files (.dat with write_dat)
                                              /fitfiles_{material}/    .fit files
                                              /slurm_jobs/             jobs submitted to the cluster

Steps already done are skipped and their results reloaded, unless ``redo=True``: running a notebook again is
safe. The ``.fit`` files of a previous analysis are never overwritten: a new analysis writes to a new folder.

Configuration files
-------------------

Every batch module has a nested dictionary ``DEFAULT_CONFIG``; a YAML file gives only the values that
differ. ``load_config()`` reads it, adds the defaults, expands ``~`` and relative paths, relocates a file
written on another computer, and ``check_config()`` refuses unknown or misspelled keys. Templates:
``LaueTools/notebooks/{topic}/config_template.yaml``. The meaning of every key and its default are in the
parameter tables of the reference manual (PDF) and in the docstrings of :data:`LaueTools.indexing_batch.DEFAULT_CONFIG`
and :data:`LaueTools.peaksearch_batch.DEFAULT_CONFIG`.

From a notebook
---------------

The quickstart notebook runs the whole chain on a map with a few settings:

.. code-block:: python

    from LaueTools import map_workflow as MW

    maps = MW.list_maps(MW.find_logfile(raw_data_folder))        # maps of the experiment (BLISS)
    info = MW.scan_info(maps, index)                               # folders and motors of one map
    detfile = MW.map_detfile(maps, index, 'auto')                  # last .det file before the map
    pcfg, icfg = MW.make_configs(info, 'Si', detfile)              # configs/peaksearch.yaml, indexing.yaml
    execution = MW.environment('auto')                             # 'local' or 'slurm'
    peaks = MW.run_step('peaksearch', pcfg, execution, nb_cpus=16)
    fits = MW.run_step('indexing', icfg, execution, nb_cpus=16)
    grains = MW.load_grains(icfg)                                  # .fit files of all grains
    MW.quality_maps(grains, icfg)

The specialised notebooks (:doc:`notebooks/index`) start from the configuration file of a map
(``MW.MapStart``) and expose all the parameters of one step.

From a terminal or a job
------------------------

The batch modules are also programs (multiprocessing on one computer, or one part of the images per job)::

    python -m LaueTools.peaksearch_batch --config configs/peaksearch.yaml --ncpus 32
    python -m LaueTools.indexing_batch   --config configs/indexing.yaml   --ncpus 32
    python -m LaueTools.reports configs/indexing.yaml --steps indexing segmentation

``--chunk i --nchunks n`` analyses the i-th of n parts of the images (job arrays).

Where a step runs
-----------------

.. figure:: reference_manual/figures/f_slurm.svg
   :width: 90%

   A step runs in the kernel, as a local process, or as a SLURM job; the notebook waits or comes back later.

Resources are declared in ``indexing_batch.SLURM_MACHINES``. A job stopped by its time limit is resumed:
results already on disk are kept. On a shared computer limit the processes with ``LAUETOOLS_NB_CPUS``.

Going further
-------------

* the choice of the indexing strategy, the decision parameters and their failure symptoms:
  :doc:`reference_manual/index`;
* every function: :doc:`api/index`.
