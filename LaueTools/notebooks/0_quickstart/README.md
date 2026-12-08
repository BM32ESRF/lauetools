# Laue maps quickstart (LaueTools notebook)

`laue_maps_quickstart.ipynb`: complete analysis of a 2D map of Laue patterns recorded at BM32, for new users, with one settings cell:

1. choose a map in the list of the scans of the experiment (BLISS `.h5` file of `RAW_DATA`)
   - (option) quick look without indexing: mosaic of picked Laue spots and grain imaging (maps of the
     intensity of each spot), see also `../1_optional_mosaicgrainimaging/mosaic_grainimaging.ipynb`
2. settings files written in `PROCESSED_DATA/.../configs/` (`peaksearch.yaml`, `indexing.yaml`)
3. peak search (test on one image with a plot, then all images)
4. indexing & refinement (test on one image, then all images)
   - 4b. grain-cluster refinement: each grain refined on all the images of the map -> `fitfiles_<material>_refined` (`g0` = dominant grain), default .fit files of the maps (`GRAIN_REFINEMENT`, `FIT_FOLDER`)
5. maps (dominant grain of each point): quality, orientation (IPF colors), grains, KAM, GROD
6. (option) the same analysis for a series of maps (e.g. temperatures)

Minimum settings: `EXP_ID` (proposal, with `EXP_PARENT`, e.g. `/data/visitor`: the `RAW_DATA` folder is built from them) and `KEY_MATERIAL`. Start either from scratch (`CONFIG = None`: map chosen in the table of the scans of the `.h5` logfile, `SCAN_TYPES`: `'maps'`, the 2D maps listed by `MW.list_maps()`, or `'1d'`, the 1D scans listed by `MW.list_scans()`) or from a previous configuration file `CONFIG`; `BROWSE_CONFIGS = True`: menu of all the YAML files of the experiment (`<EXP_PARENT>/<EXP_ID>`), the chosen one is `CONFIG`; menu sorted (`YAML_SORT`, or its sort menu) by default in the chronology of the acquisition of the `RAW_DATA` of each file, or by modification date. `SCAN_FILTER` narrows the list of maps of large experiments (text or dict: include / exclude texts, only SUCCESS, min nb of points ...). The calibration `.det` file is found automatically (the chosen file is printed: check it). All parameters are in the two YAML files of `configs/` (peak search: default values of the detector; the values of a `.psp` file of the LaueTools GUI can be copied in with `PSPFILE`).

- **Computations**: on the ESRF cluster (SLURM, `magnifix` partition for large jobs, else `hpc6/7/8`) when the notebook runs on https://jupyter-slurm.esrf.fr (`sbatch` available), otherwise on the current computer with all its cpus (`EXECUTION = 'auto'`). The notebook waits for the end of the cluster jobs; interrupting the wait does not stop the job and running the cell again waits for the same job.
- **Safe to run again**: steps already done are reloaded, not computed again (`REDO = True` to compute again). Images are only read; results are written in `PROCESSED_DATA` (or `OUTPUT_ROOT`).
- The code is in `LaueTools/map_workflow.py`, which uses `peaksearch_batch.py` and `indexing_batch.py`. The settings files written here are those of the detailed notebooks `../2_peaksearch/peaksearch_map.ipynb` and `../3_indexing/*.ipynb` (strain, lattice parameters, interactive grain browser).

## Indexing advisor

`indexing_advisor.ipynb`: answer a few questions (materials, substrate, images of the map, grain size in map steps,
grains per image, exposure, spots per image, computers you can use: this one, the shared GPU workstation, jupyter-slurm, magnifix
cpu or GPU nodes, hpc6/7/8; trained classifier models) and get the indexing method, the notebooks to run in order,
the changes of `configs/indexing.yaml` (optionally written in a new file `<name>_advised.yaml`), the computer and an
order of magnitude of the time. The aim is a pertinent analysis in a reasonable time, not an optimised one.
The notebook first tests this computer (cpus, memory, GPU usable by torch, SLURM partitions open to you, speed of a
core) and guesses who you are: A external user in a home laboratory, B external user on ESRF resources (jupyter-slurm
session, VISA / docker instance), C BM32 staff (+ the shared GPU workstation, whose host name is given in the setting `WORKSTATION`, magnifix cpu and GPU nodes); the advice and the settings
written for the notebooks only use what is open to you and reachable (`PROFILE`, `RESOURCES = 'auto'`). In a
terminal: `lauetools-advisor resources`.
The advice uses the records of previous analyses (`LaueTools/advisor_records.yaml`, a team file given by
`LAUETOOLS_ADVISOR_DB`, your `~/.lauetools/advisor_records.yaml`): add yours with `record_from_map()` /
`add_record()` (sections of the notebook), describing the data without names. Code: `LaueTools/indexing_advisor.py`
(also `lauetools-advisor` in a terminal).
