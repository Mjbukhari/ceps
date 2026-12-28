# Y6 film CEPS run for the Unity cluster

Start with GUIDE.md. It goes step by step from the Mac terminal to the results zip.

- settings.py: the stopping rule (target window), GPU-hour cap, level of theory, cluster settings
- run_all.sbatch: the whole run (submit once; submit again to continue after a stop)
- gpu_test.sbatch: 15-minute check of the GPU code against the paper's value for crystal molecule 1
- setup_env.sh: one-time software install
- y6ceps/: the code (driver.py loop, tddft.py GPU worker, film.py film Hamiltonian and Theorem 4 certificate,
  diab.py diabatization, jobs.py queue, model/ the CEPS element models)
- inputs/: the 4,000-molecule film (4 ps frame, truncated Y6), the crystal molecules and pairs, the paper's crystal energies
