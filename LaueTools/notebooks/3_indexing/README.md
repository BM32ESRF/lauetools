# Indexing a map of Laue patterns (LaueTools notebooks)

**Which method? Ask the advisor first** (`LaueTools/indexing_advisor.py`): from the materials, the grains per image or in the map, the grain size (in map steps), the number of images, the exposure and the resources you can use (local, shared GPU workstation, jupyter-slurm, magnifix cpu or GPU nodes, hpc6/7/8), it recommends the method, the notebooks to run in order, the changes of `configs/indexing.yaml`, the resource (`EXECUTION`, `SLURM_MACHINE`, ...) and an order of magnitude of the time. In a terminal: `lauetools-advisor` (questions) or `lauetools-advisor --materials Zr,Cr --nb-points 14641 --grains-per-image 6 --resources local,jupyter-slurm,magnifix-h200 --classifier-models Zr,Cr`; in a notebook: `from LaueTools import indexing_advisor as ADV; ADV.widget()` or `print(ADV.advise(['Cu'], grain_size=10, nb_points=20000))`. Notebook: `../0_quickstart/indexing_advisor.ipynb` (also records of previous analyses, see its README). With `CONFIG` and `WRITE = True` (or `--config configs/indexing.yaml --write`) the advisor writes `indexing_advised.yaml` and `advice_<notebook>.yaml`: set `ADVICE = '<advice file>'` in the first cell of notebook 1, 1b, 1c or 1d and its settings are used. At the end of these notebooks, *Record this analysis* (`RECORD_OUTCOME`, `RECORD_ADD`) stores the result for the next users (`lauetools-advisor records ...`, user guide §8.3.1).

Three notebooks, one YAML configuration file per map (dataset). In an experiment the maps may be of different samples and materials and, rarely, of different detector positions (calibrations): with `CONFIG = None` (map chosen in the table of the scans, STEP 0) each map gets its own `configs/peaksearch.yaml` and `configs/indexing.yaml` in its `PROCESSED_DATA` results folder (as the quickstart notebook writes them), the calibration being the last `.det` file acquired before the map. Or a file of your own (below):

| notebook | input | output |
|---|---|---|
| `01_index_refine.ipynb` | `.cor` files (peak search results) | `.fit` files (hkl, UB matrix, strain per grain) |
| `01b_index_refine_substrate.ipynb` | `.cor` files with spots of a substrate | `.fit` files of the substrate and of the material (one folder each) |
| `01c_index_refine_multimaterials.ipynb` | `.cor` files with several materials | `.fit` files of each material (one folder each), phase map |
| `02_postprocess_maps.ipynb` | `.fit` files | maps and statistics: indexing quality, strain, lattice parameters, orientation |
| `03_segmentation_grains.ipynb` | `.fit` files | grains (orientation clusters), KAM, GROD, boundaries |
| `04_grains_depth_stacking.ipynb` | grains refined over the map: grain-cluster refinement (`grain_refinement/<material>`, default) or `03_segmentation_grains.ipynb`, section COMPLETE THE GRAINS (`<fit_folder>_mapgrains`) | depth metrics of each grain (survival of the expected spots vs energy, spectral absorption depth), 3D stacking of convex grains fitted to their footprints (`LaueTools/grain_stacking.py`) |
| `x10_hardware_benchmark_pairs_refine.ipynb` | `.cor` files of a large map (Cr + Zr) | times of the indexing (`indexing_pairs_refine`) and of the grain-cluster refinement on the SLURM nodes of `magnifix` (cpu, H200, L40S nodes): speed-up per node kind and number of nodes (BM32 cluster benchmark) |
| `x10b_hardware_benchmark_stage2_cr_screening.ipynb` | indexing results of notebook 10 | stage 2 only (clustering, screening, strain refinement) with the tighter Cr screening (min rate 0.6) |
| `x11_rerun_stage2_maps.ipynb` | maps already indexed with `indexing_pairs_refine` | grain-cluster refinement (stage 2) again on all the maps, one whole-node job per map on the GPU nodes, dispatch by predicted time; new `grain_refinement_v*` folders |
| `x14_multigrain_map.ipynb` | `.cor` files and `.fit` files of a previous indexing (one grain per image is enough) | all the grains of each image (twins, variants, grains sharing spots): grain-cluster refinement of notebook 11 with the option `multigrain` (detection on all the spots, settings of pseudo-symmetric cells, refinement on own spots); `grain_###` folders, grain table, `fitfiles_<material>_refined`, maps per domain / variant |
| `x15_multigrain_indexing_test.ipynb` | nothing (simulated patterns) | interactive test of the indexing of a pattern of several grains of a known cell (twins, variants, random): grains found, false grains, strain error, time, LaueTools (spot removal) vs without spot removal |

The code is in the LaueTools modules `indexing_batch.py` (configuration, indexing, multiprocessing), `indexing_sequence.py` (sequences of indexing steps: substrate, several materials; section `sequence` of the configuration) and `orientationclustering.py` (segmentation).

Notebooks 1b and 1c write one configuration per folder of .fit files (`<config>_<folder>.yaml`): use it as `CONFIG` in notebooks 2 and 3.

**Grain-cluster refinement on all the images (end of notebooks 1, 1b, 1c, 1d, quickstart STEP 4b)**: the grains found by the indexing (orientation clusters) are screened and refined on every image of the map (`LaueTools/cluster_strain_refinement.py`, `CSR.refine_indexed_map()`). Results next to the .fit folder of the indexing (never modified): `fitfiles_<material>_refined` (usual .fit files per image, `g0` = **dominant grain**, i.e. most indexed spots, then the other grains of the image; `refined_index.csv`: origin of each file) and `grain_refinement/` (`<material>/grain_###/`: each grain at all the images where it is found, tables, report). `fitfiles_<material>_refined` is the **default .fit folder** of notebooks 2, 3, 4 and of the quickstart maps (`FIT_FOLDER = None`, `MATERIAL` to choose the material); if there is none, the fit_folder of the configuration is used and the other folders of .fit files of the map are listed (`IB.default_fit_folder()`, `IB.fit_folder_candidates()`). Notebook 3 then browses the grains of the refinement grain by grain with their refined .fit files.

**Error bars** (`LaueTools/strain_uncertainty.py`): the grain tables `grains_<material>.csv` of the grain-cluster refinement have the columns `exx_err` ... `eyz_err`, `eq_vm_err`, `b_err`, `c_err`, `alpha_err`, `beta_err`, `gamma_err`, `rot_err`: 1σ random error bars (noise of the spot positions) from the covariance of the strain refinement, deviatoric strain in the sample frame (X_s in the surface, projected along the incoming beam; Y_s horizontal, perpendicular to the beam; Z_s outward normal). For any folder of .fit files: `SU.fitfolder_uncertainty(fit_folder)`; systematic part from the calibration and the source depth: `SU.calibration_covariance(calib_fit_file)`, then `calib_cov=`, `depth_sigma=` (user guide §12.2).

**Optional final step: rejection of the suspicious Laue spots** (`SPOT_REJECTION` in the same cells, `LaueTools/spot_selection.py`): `'lmeds+rls'` (recommended), `'lmeds'`, `'lmeds+loo'` or `'loo'`. The spots of each refined grain whose position is inconsistent with the others (least median of squares on the analytic strains of 4-spot quadruplets, then reclassification of all the spots from the least-squares fit, which makes the choice reproducible; leave-one-out residuals) are removed and the grain is refined again by LaueTools (strain noise between neighbouring points of a Cr/Zr map: Zr 4.2 -> 2.2e-4, Cr 2.6 -> 2.2e-4, whole scan0006 map with `'lmeds+rls'` Zr 2.23e-4, Cr 2.48e-4; median pixdev Zr 0.57 -> 0.42 px, Cr 0.41 -> 0.40 px). For results already computed: `REJECT_SPOTS_EXISTING = True` (`CSR.reject_spots_indexed_map()`, new folder `grain_refinement_<method>`), all the pairs_refine maps on SLURM: notebook 11 (`SPOT_REJECTION`, `REJECT_EXISTING`).

**Several grains per image sharing spots (twins, variants)**: `x14_multigrain_map.ipynb`, after a first indexing of the map (notebook 1, one grain per image). Same workflow as notebook 11 (`cluster_strain_refinement.refine_clusters_map`: orientation segmentation of the previous indexing, screening of every grain-cluster on every image) with the option `multigrain` (`LaueTools/multigrain.py`): at each image the screened clusters are only candidates, kept while they explain enough spots not explained by the clusters kept before (all the spots: the spots of a grain are not removed before searching the next one, so a second grain sharing many spots with the first one is still found, and a nearly equivalent orientation of a kept cluster, e.g. 180° pseudo-symmetric, is rejected); pseudo-symmetric cells (e.g. NiMnGa 5M) are put in the setting of smallest deviatoric strain (a refinement may converge to a wrong setting with a false strain of several 10⁻³); the spots common or close (3 px) to two grains are left out of the refinement of each grain. Clusters closer than 1° share one label in the maps (`MG.label_groups`). Results in a new folder (`RESULTS_ROOT`, default `<parent of the fit folder>/multigrain`; previous .fit files only read), same layout as notebook 11. `STEPS` gives the map axes in µm.

**Test of the indexing of several grains of a known cell**: `x15_multigrain_indexing_test.ipynb` (`LaueTools/multigrain_sim.py`, GUI `multigrain_gui.py`), like notebook 12 for an unknown cell. Patterns of 1 to 4 grains of one material simulated with the BM32 intensity model (random atoms of one element, or the 5M structure of NiMnGa), related by a twin law (`60 [1 1 1]`, `180 (1 1 2)`), a variant of a cubic parent (`variant 3`), a pseudo-symmetric setting or random, with volume fractions, detection limit, unresolved close spots, noise, missing and false spots. Indexed by LaueTools (`nbGrainstoFind`, spots of each grain removed) and without spot removal (as in notebook 14: laws applied to the grains found, all the spots, refinement on own spots); for each simulated grain: found, misorientation, spots, pixdev, strain error; false grains; time. LaueTools options can be taken from the configuration of a measured map (`CONFIG`).

**Unknown cell (test on simulated patterns)**: `x12_unknown_cell_four_spots.ipynb`, indexing of a single Laue pattern without lattice parameters nor symmetry (`LaueTools/unknowncell.py`). Type 6 lattice parameters, the energy max (20 keV by default, 27 keV at most) and, as an option, a degradation of the pattern, choose your own 4 spots (clicks) or leave the choice to the indexer, then *Start the indexer*: the detector frame and the gnomonic plane show the 4 spots which gave the prediction and whether it is correct. No configuration file.

**Unknown cell of a measured pattern**: `x13_unknown_cell_cor.ipynb`, the same indexer on an experimental `.cor` file (`LaueTools/unknowncell_cor.py`): lattice, conventional cell, reliability, indexed spots, `UB` and `B0`, materials of LaueTools with the same lattice. The detector geometry of the file is used (any calibrated geometry, `kf_direction: Z>0`); a calibration error lowers the symmetry found. No configuration file.

## Quick start

1. create `configs/my_experiment.yaml`, either by copying and editing `config_template.yaml` (folders, detector, map dimensions, material, indexing parameters), or without editing YAML by hand:
   ```python
   import LaueTools.indexing_batch as IB
   IB.new_config('configs/my_experiment.yaml', cor_folder='/data/.../corfiles', prefix='img_', mapdims=[51, 51],
                 fit_folder='/data/.../fitfiles', key_material='Al', nbGrainstoFind=1)
   ```
   (`template='configs/other_experiment.yaml'` starts from another experiment; a misspelled parameter name raises an error)
2. in the first code cell of each notebook set `CONFIG = 'configs/my_experiment.yaml'`
3. run `01_index_refine.ipynb`: check the configuration, test the indexing parameters on one image, save the good ones with `cfg = IB.save_config(cfg, 'configs/my_experiment_v2.yaml', params=params_test)`, then run the batch
4. run `02_postprocess_maps.ipynb` and `03_segmentation_grains.ipynb` with the configuration file used for the batch

Only the configuration file changes from one map (or experiment) to another. Keep it next to your results so that you can reproduce the analysis: one file per analysis variant (e.g. nb of grains, `fit_folder`) rather than values overwritten in the notebooks.

## Large maps: subfolders (option)

If the `.cor` files are in subfolders `<cor_folder>/images_0_9999/`, `images_10000_19999/`, ... (peak search with `output: nbfiles_per_folder`, see `../2_peaksearch/`):

```yaml
scan:
  nbfiles_per_folder: 10000     # null (default): all .cor files in cor_folder
  subfolder_prefix: images_
output:
  fit_subfolders: false         # false (default): all .fit files in fit_folder; true: same subfolders in fit_folder
```

With `fit_subfolders: true`, `02_postprocess_maps.ipynb` and `03_segmentation_grains.ipynb` read the `.fit` files in the subfolders (`IB.fitfiles_layout(cfg)`); `IB.corfile_path(cfg, i)` and `IB.fitfile_path(cfg, i, grainindex)` give the path of the files of image `i`.

## Batch mode (optional)

The first code cell of each notebook is tagged `parameters`, so the notebooks can run without a browser with [papermill](https://papermill.readthedocs.io):

```bash
papermill 01_index_refine.ipynb run_my_experiment.ipynb -p CONFIG configs/my_experiment.yaml -p NB_CPUS 64
```

## Examples

`configs/` contains the configurations of BM32 datasets (Al/Al2Cu, MgO, Zr, Zn, ZrO2). They need access to the ESRF `/data` file system.

## HTML versions

The `.html` files show the notebooks with the outputs of an example run (MgO), anonymized: proposal id, date, sample and dataset names, machine names and local paths are replaced by `<proposal>`, `<date>`, `<sample>`, ... in the code, the printed outputs and the figures.

```bash
# saved outputs (only texts are anonymized: check the figures)
python -m LaueTools.scripts.notebook_to_html 01_index_refine.ipynb --anonymize -p CONFIG=configs/my_experiment.yaml
# notebooks executed again (temporary copy, static figures, texts of the figures anonymized)
python -m LaueTools.scripts.notebook_to_html 02_postprocess_maps.ipynb 03_segmentation_grains.ipynb \
    --anonymize --execute -p CONFIG=configs/my_experiment.yaml
```

Names to be replaced are found in the `/data/visitor/` paths of the notebook and of the configuration file. Other names (e.g. a sample name used alone in a title) can be added in a YAML file: `--anonymize my_rules.yaml` (see the docstring of `LaueTools/scripts/notebook_to_html.py`). `01_index_refine.ipynb` is not executed again: it would index the whole map (or submit SLURM jobs) again.
