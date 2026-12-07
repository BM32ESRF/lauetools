.. _installation:

############
Installation
############

From PyPI
=========

LaueTools needs Python 3.9 or newer.

.. code-block:: shell

   pip install lauetools                 # core, notebooks' modules and GUIs (wxPython)
   pip install "lauetools[all]"          # + DAXM (numba, photutils), HDF5 summaries (tables), notebooks widgets

Optional extras: ``daxm``, ``hdf5``, ``notebook``, ``webpdf`` (PDF export of notebooks with a headless
browser), ``ml`` (PyTorch, for the hkl classifier and LaueNN). Optional packages are imported only where they
are needed: the core works without them.

wxPython (GUIs) has wheels for Windows and macOS. On Linux, take the wheel of your distribution from
https://extras.wxpython.org/wxPython4/extras/linux/ or install it with conda (``conda install -c conda-forge
wxpython``) before LaueTools.

From the sources
================

.. code-block:: shell

   git clone https://github.com/BM32ESRF/lauetools.git
   cd lauetools
   pip install -e .

Example data and notebooks
==========================

.. code-block:: shell

   lauetools-copy -d my_folder               # notebooks, tutorials, scripts, small example images
   lauetools-copy -d my_folder --download    # + example images of the GitHub release

Materials
=========

Materials (lattice parameters, extinction rules) are read from ``materials.yaml``. To add your own ones,
copy it to a writable folder and edit it, or use the command:

.. code-block:: shell

   lauetools-copy-materials
   lauetools-add-material -mat Aluminum -l '4.05 4.05 4.05 90 90 90' -e fcc

Building this documentation
===========================

.. code-block:: shell

   pip install -r doc/requirements.txt
   sphinx-build -b html doc doc/_build/html     # then open doc/_build/html/index.html

The API pages (``doc/api/``) are generated from the source at each build.
