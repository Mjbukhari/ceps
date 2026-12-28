# CEPS against published ML Hamiltonian models (amorphous pentacene film)

Same random training pairs and the same 1,427 held-out pairs for every model; magnitudes |J| are compared.
- `build_set.py`: dimer geometries (Packwood group data, not included), TDDFT couplings, CEPS couplings.
- `features.py`: ANI-1x atomic environment vectors (network of Ren, Chen and Liu, JPCL 2025) and sorted
  intermolecular Coulomb terms (kernel ridge regression, Farahvash et al., JCP 2020).
- `bench.py`: learning curves for CEPS, transition-charge couplings (Cignoni et al., JCTC 2023), kernel model and
  network; `bench_full.py` saves the 3,500-pair predictions; `states.py`: three lowest film states from each model.
- `fig_ml2.py`: the figure (exact TDDFT values against each model); `fig_ml.py` is the first draft. Results: `ml_bench.json`, `ml_states.json`.
```bash
python3 build_set.py <dimer folder> EET_Data.txt pent_parity.npz desc2.pkl set.npz
python3 features.py set.npz feat.npz
python3 bench.py set.npz feat.npz ml_bench.json 12,27,50,100,200,400,800,1600,3500 ceps,tresp,krr,ani
python3 bench_full.py set.npz feat.npz ml_b2.json 3500 krr,ani
python3 states.py set.npz EET_Data.txt ../pent_compare.npz ml_bench ml_states.json
python3 fig_ml2.py set.npz pent_parity.npz
```
