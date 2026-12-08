Notebooks
=========

The Jupyter notebooks of ``LaueTools/notebooks/{topic}/`` drive the workflows of :doc:`../workflows`. Each
folder has a ``README.md`` (shown below) and a ``config_template.yaml``. The first code cell of every notebook
is tagged ``parameters``: it holds all the settings, so that a notebook can also be run by papermill or
submitted to a SLURM cluster. Copy them where you work with::

    lauetools-copy -w notebooks -d my_analysis_folder

The folders are numbered in the order of an analysis:

- ``0_quickstart``: start here (the whole map in one notebook, and the indexing advisor);
- ``1_optional_mosaicgrainimaging``: optional quick look at the map (mosaic, grain imaging), before or instead of
  indexing;
- ``2_peaksearch`` then ``3_indexing``: the core of every analysis (peak search, then indexing, strain refinement,
  maps and grains);
- ``x_daxm``, ``x_simulation``, ``x_spotshape``: specific workflows (depth-resolved Laue, simulation, spot shapes).

In ``3_indexing`` the main notebooks are numbered ``01`` (one of ``01``, ``01b``, ``01c``, ``01d``) to ``04``; the
notebooks for specific cases (several grains sharing spots, unknown unit cell, benchmarks) start with ``x``.

.. toctree::
   :maxdepth: 1

   0_quickstart
   1_optional_mosaicgrainimaging
   2_peaksearch
   3_indexing
   x_daxm
   x_simulation
   x_spotshape

.. figure:: ../reference_manual/figures/f_notebooks.svg
   :width: 100%

   Map of the notebooks: order of use and files exchanged.
