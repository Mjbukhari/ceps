# Y6 CEPS on Kaggle: run sheet

Datasets to create once (Kaggle > Datasets > New):
- y6-ceps-wheels : the 5 .whl files in y6-ceps-wheels/ (offline install).
- y6-ceps-pairs  : pairs.json. I send a new pairs.json for each stage; upload it as a new version of this dataset.

Notebooks (File > Import Notebook). Change only BATCH. Save Version > Save & Run All (Commit).
1. 1_y6_gpu_dimers.ipynb   Accelerator GPU T4 x2 (both GPUs are used together). Dimer TDDFT (the only GPU work).
2. 2_y6_cpu_monomers.ipynb Accelerator None.     Single-molecule TDDFT (CPU, no GPU hours).
3. Film MD notebook        comes after the Y6 crystal file (CCDC 2015912 / OHUBUR).

Inputs for every run: y6-ceps-wheels, y6-ceps-pairs (newest version).
Resume: if a run stops early, run the same notebook with the same BATCH and add the stopped run's
output as an extra input. It copies finished results forward and skips them. Output layout:
results/mono/mol_XXXXX.npz, results/dimers/dimer_<pair>.npz, results/summary_*.json, log_<kind>_<batch>.txt.

Today: notebook 1 with BATCH="probe" and notebook 2 with BATCH="probe". Send me both output zips + logs.
Level: CAM-B3LYP, omega 0.10 (alpha 0.19, alpha+beta 0.65), 6-31G, TDA, methyl side chains;
4 monomer states, 10 dimer states; projection diabatization done afterwards (diab_local.py).
