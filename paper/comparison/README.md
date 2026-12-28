# Comparison with the published calculations

Each figure redraws a published result from its full calculation and places the CEPS result on top.
Figures are written to `figures_ncs/comparison` (PDF copies here).

| figure | data script | plot script | inputs |
|---|---|---|---|
| `cmp_dialect`: DIALECT blend, absorption and certified windows of the three lowest states | `dialect_compare_data.py` (same model and loop as `../dialect/ceps_validation/ceps_dialect.py`) | `fig_cmp_dialect.py` | `../dialect/blend100`, descriptors from `his_feats.py`, `his_feats2.py`, `gauge.py`; output `dialect_compare.npz` |
| `cmp_pentacene`: amorphous pentacene film, coupling distribution, density of states, certified windows | `pent_compare_data.py` | `fig_cmp_pentacene.py` | film data of Wechwithayakhlung, Packwood et al. (not included), `../pentacene/run_new_12_0.json` |
| `cmp_ren`: Ren, Chen and Liu aggregates, their network against CEPS with 1 or 2 recomputed pairs | `ren_compare_data.py` (uses `ceps.io.ren`) | `fig_cmp_ren.py` | Figshare 10.6084/m9.figshare.28012238; output `ren_compare.json` |
| `cmp_y6`: Y6 end-group twist and lowest state against Pratik et al. | | `fig_cmp_y6.py` | `../figures/twist_mono.npz` |
| `cmp_cost`: error against pair calculations, and the pair calculations of each study | | `fig_cmp_cost.py` | `../pentacene/run_new_12_0.json`, `../dialect/ceps_validation/results.json` |

Commands, in the order they were run:
```bash
python3 dialect_compare_data.py aligned.pkl feats.pkl ../dialect/blend100/sheet.pkl x train.json 80 dialect_compare.npz
python3 fig_cmp_dialect.py dialect_compare.npz
python3 pent_compare_data.py EET_Data.txt pent_parity.npz ../pentacene/run_new_12_0.json pent_compare.npz
python3 fig_cmp_pentacene.py pent_compare.npz
python3 ren_compare_data.py ../../src <folder with oos-perylene and oos-tetracene> ren_compare.json
python3 fig_cmp_ren.py ren_compare.json
python3 fig_cmp_y6.py ../figures/twist_mono.npz
python3 fig_cmp_cost.py ../pentacene/run_new_12_0.json ../dialect/ceps_validation/results.json
```
`train.json` lists the 27 TDDFT pairs of the blend (24 training, 3 blind). The oTtTet set of Ren et al. is left out:
its reference Hamiltonians are not on the meV scale of the other sets.
