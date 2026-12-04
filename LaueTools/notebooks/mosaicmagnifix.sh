#!/bin/bash -l
#SBATCH -n 1                # Number of tasks
#SBATCH -c 120               # CPUs per task
#SBATCH -p magnifix
#SBATCH --time=00:01:00    # Time limit
#SBATCH --mem-per-cpu=80M

module load mamba
conda activate /data/bm32/inhouse/SOFT/lauetoolsDEV

which python
echo 'launching python script for mosaic'
python /data/bm32/inhouse/LAUESCRIPTS/notebooks/LaueTools_script/mosaic_compute.py --config /data/visitor/{proposal}/bm32/{date}/RAW_DATA/{sample}/{sample}_{dataset}/scan0001/mosaic_config.json --ncpus 120