Notebooks
=========

The Jupyter notebooks of ``LaueTools/notebooks/{topic}/`` drive the workflows of :doc:`../workflows`. Each
folder has a ``README.md`` (shown below) and a ``config_template.yaml``. The first code cell of every notebook
is tagged ``parameters``: it holds all the settings, so that a notebook can also be run by papermill or
submitted to a SLURM cluster. Copy them where you work with::

    lauetools-copy -w notebooks -d my_analysis_folder

Start with the quickstart notebook; the other folders follow the order of an analysis.

.. toctree::
   :maxdepth: 1

   quickstart
   peaksearch
   indexation
   mosaicgrainimaging
   spotshape
   daxm
   simulation

.. figure:: ../reference_manual/figures/f_notebooks.svg
   :width: 100%

   Map of the notebooks: order of use and files exchanged.
