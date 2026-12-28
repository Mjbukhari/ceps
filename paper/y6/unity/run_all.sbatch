#!/bin/bash
#SBATCH --job-name=y6-ceps
#SBATCH --partition=uri-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=5-00:00:00
#SBATCH --output=driver_%j.out
# The whole Y6 CEPS run. This job does the certificate work on a CPU and sends the TDDFT to GPU jobs by itself.
# If it stops (time limit, maintenance), submit it again: it carries on from results/.
HERE="$SLURM_SUBMIT_DIR"; cd "$HERE"; source env.sh
export Y6_ROOT="$HERE" Y6_RESULTS="$HERE/results" OMP_NUM_THREADS=4
python -u -m y6ceps.driver
