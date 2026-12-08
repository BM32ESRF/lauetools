# LaueTools notebooks

The folders are numbered in the order of an analysis:

```
0_quickstart                     start here: the whole map in one notebook, and the indexing advisor
1_optional_mosaicgrainimaging    optional: quick look at the map (mosaic, grain imaging), before or instead of indexing
2_peaksearch                     core: peak search of the images of a map (images -> .cor files)
3_indexing                       core: indexing and strain refinement (.cor -> .fit), maps, grains
x_daxm                           specific workflow: depth-resolved Laue microdiffraction (wire scans)
x_simulation                     specific workflow: simulation of Laue patterns
x_spotshape                      specific workflow: lattice rotations from the shapes of the spots
```

In `3_indexing`, the main notebooks are numbered in their order of use: `01_index_refine` (or one of its variants
`01b` substrate, `01c` several materials, `01d` guided by the neighbours), `02_postprocess_maps`,
`03_segmentation_grains`, `04_grains_depth_stacking`. Notebooks for specific cases start with `x` (several grains
sharing spots, unknown unit cell, benchmarks).

Each folder has a `README.md` and, when its notebooks need one, a `config_template.yaml`. The first code cell of
every notebook is tagged `parameters`: it holds all the settings. Copy the notebooks where you work with
`lauetools-copy -w notebooks -d my_analysis_folder`.

The notebooks at the top of this folder are older tutorials, kept for reference.
