#!/bin/bash
#SBATCH --job-name=y6-gputest
#SBATCH --partition=uri-gpu
#SBATCH --constraint=a100-80g|h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=02:00:00
#SBATCH --output=gpu_test_%j.out
# Checks the GPU code on one crystal molecule against the paper's value, and measures the speed. About 5 to 15 minutes.
HERE="$SLURM_SUBMIT_DIR"; cd "$HERE"; source env.sh
nvidia-smi -L
export Y6_ROOT="$HERE" Y6_RESULTS="$HERE/gpu_test_results" OMP_NUM_THREADS=8
python -u - <<'PY'
import json, time, sys, os
sys.path.insert(0, os.environ["Y6_ROOT"])
from y6ceps import tddft, driver
job = [j for j in driver.crystal_jobs() if j["name"] == "cmol_00001"][0]
t = time.time(); r = tddft.run(job, os.environ["Y6_RESULTS"])
ref = json.load(open("inputs/crystal_reference_meV.json"))["mono"]["mol_00001"]
d = max(abs(a - b) for a, b in zip(r["E_meV"], ref))
print(f"Y6 molecule on this GPU: {time.time()-t:.0f} s (Kaggle T4: about 730 s)")
print("energies (meV):", r["E_meV"]); print("paper (meV):   ", ref)
print("PASS" if d < 2.0 else "CHECK", f"largest difference {d:.2f} meV")
PY
