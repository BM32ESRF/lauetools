# Architecture

## Layers

:::fig f_layers

The **core** simulates, recognises and refines. It is old, well exercised, and free of any optional dependency. The **batch** layer wraps it for one image, then for thousands, driven by a YAML file. The **workflow** layer finds the scans of an experiment, writes the configurations, launches each step in the kernel or on the cluster, and reloads what is already done. The **notebooks** only set parameters, call the workflow layer and show figures. The **graphical interfaces** call the core directly and are the way to understand one pattern.

Optional packages (torch, numba, tables, wxPython, ipywidgets, plotly) are imported where they are needed, so that the core imports without them.

## Configuration system

Each module of the batch layer has a nested dictionary `DEFAULT_CONFIG`. A YAML file gives the values that differ. Reading goes through `load_config()`:

1. the file is read; former key names are translated (`_KEY_ALIASES`, for instance `NBMAXPROBED` becomes `MAXINDEXPROBED`);
2. default values are added;
3. `~` and environment variables are expanded; relative paths are relative to the folder of the file;
4. a configuration written on another computer is relocated (`generaltools.relocate_config_paths()`);
5. `check_config()` refuses unknown keys: a misspelled parameter is an error, never silently ignored.

`new_config()` writes a file from a template with changed values; `save_config()` writes the parameters changed in memory, with the comments of the original file. `show_config()` prints the configuration with the changes marked.

> **Rule.** A new parameter must be added in `DEFAULT_CONFIG` and in the template of the notebook. Otherwise the configuration check refuses it.

## Start of a notebook

:::fig f_start

`MapStart` (for maps) implements this logic for all the notebooks of a map. `DETFILE = 'auto'` takes the last `.det` file acquired before the map: the file found is printed and must be checked.

## Where a step runs

:::fig f_slurm

Resources are declared in `indexing_batch.SLURM_MACHINES` and `workflowlauncher.COMPUTING_RESOURCES`. A job stopped by its time limit is resumed: results already on disk are kept.
