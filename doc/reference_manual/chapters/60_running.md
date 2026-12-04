# Running large analyses

## Local or cluster

Partitions and nodes are declared in `SLURM_MACHINES`; GPU nodes are requested with `gres`. `choose_slurm_machine()` picks a machine from the idle cores. `run_step(..., report=True)` writes the report at the end of a step.

> **On a shared computer.** Limit the number of processes (`LAUETOOLS_NB_CPUS`), pin the long jobs, and prefer SLURM. A script that starts process pools must have a `if __name__ == '__main__':` guard: with the spawn method every child runs the script again.

## Environment variables

| Variable | Effect |
|---|---|
| `LAUETOOLS_FIT_DELETE_ROOTS` | folders where `.fit` files may be replaced |
| `LAUETOOLS_NB_CPUS` | number of processes |
| `LAUETOOLS_MR_DEVICE` | device of the matching rates: `auto`, `cuda`, `cpu` |
| `LAUETOOLS_VECTORIZED_MATRICES` | candidate matrices by arrays (1) |
| `LAUETOOLS_FAST_STRAIN_FIT` | smooth residues (1, default) |
| `LAUETOOLS_HKLCLASSIFIER_MODEL`, `LAUETOOLS_HKLCLASSIFIER_MODELS_DIR`, `LAUETOOLS_HKLCLASSIFIER_DATA_DIR` | model file, library folder, folder of the temporary training data |
| `LAUETOOLS_SLURM_SUBMIT_HOST` | host where the SLURM commands run |

## Reports

`reports.report()` rebuilds the figures of each step from the files on disk and writes a PDF (title page with the key numbers, then one figure per page). It only reads results. Steps: `peaksearch`, `grainimaging`, `indexing`, `segmentation`, `quickdaxm`, `grid`, `reconstruction`.

```text
python -m LaueTools.reports {configuration file or results folder} --steps indexing segmentation
```

# Graphical interfaces: map

:::fig f_gui

The next chapter gives the boards, buttons and their effect, from the user guide.
