# CEPS: Certified Pair Selection for exciton Hamiltonians

CEPS computes the excited states of large molecular films from a few reference pair
calculations, with a certificate that says how far each energy can be from the reference
and which pair to compute next.

The exciton Hamiltonian of a film is a sum of pair blocks in a basis of local (LE) and
charge-transfer (CT) configurations. CEPS

1. predicts every pair block from physical descriptors (transition-charge couplings,
   frontier-orbital overlaps, hole-electron and charge-quadrupole energies) with linear
   Delta-models fitted on a few reference pairs, each element with an error bar;
2. bounds the error of the target states as a sum of per-pair indicators, computed from
   the cheap Hamiltonian alone;
3. recomputes the pairs with the largest indicators and repeats;
4. truncates the CT space with energy windows that bracket every target eigenvalue.

On a 100-molecule pentacene:tetracene film, 24 TDDFT pairs predict all 341 pair blocks to
2 meV (couplings) and 12 meV (CT energies), and the certificate brings the worst-case bound
of the three lowest states from 150 to 43 meV with 40 recomputed pairs, where distance-based
choices leave 120 to 141 meV.

## Install
```bash
pip install -e .            # core: numpy, scipy
pip install -e ".[all]"     # + PySCF (descriptors, pair calculations), h5py, pandas
```

## Reproduce the paper's blend results
```bash
pip install -e ".[test]"
ceps-reproduce              # prints every number (about 3 minutes)
pytest                      # 24 tests; checks them against the manuscript
```
The raw TDDFT pair blocks of the blend ship in `data/blend` (0.5 MB). The tests on the
Ren, Chen and Liu Hamiltonians need their public data (see `data/README.md`) and are skipped
otherwise.

## Quick start
```python
import ceps
from ceps.datasets.blend import load_blend

ds = load_blend()                       # 27 TDDFT pair blocks + film geometry
model = ds.model()                      # Delta-models on the 24 training pairs
eps, rms = model.error_bars()           # leave-one-out error bars of the 21 elements
ham = ds.film(model, eps, rms)          # 882-state film Hamiltonian, CEPS format,
                                        # with long-range J between all other molecules
ham.save("blend_film.h5")

cert = ceps.Certificate(ham, n_states=3)
cert.energies                           # lowest states (meV)
cert.bound                              # worst-case first-order bound per state (meV)
cert.top_pairs(10)                      # the ten pairs to compute next

H = ham.assemble()
log = ceps.select_ct(H, range(ham.n_le_states), ham.ct_pair_blocks(), tau=1.0)
log[-1]["width"]                        # certified window on the truncated CT space
```
See `examples/blend_walkthrough.py` and, for a new system with PySCF,
`examples/your_own_system.py`.

## Your own pair calculations
```python
from ceps.io.pyscf_dimer import monomer_tda, pair_block
from ceps.monomer import rotate_monomer

ref = monomer_tda(atoms_of_one_molecule, basis="6-31g", xc="wb97x", n_le=2)  # once per species
A, B = rotate_monomer(ref, atoms_A), rotate_monomer(ref, atoms_B)          # same gauge everywhere
res = pair_block(A, B, xc="wb97x")       # 6x6 diabatic block (meV) + captured weights
```
Q-Chem and TeraChem readers are placeholders: they will be written against sample outputs
(please open an issue with one monomer and one dimer output). Aggregates in the Ren, Chen and
Liu CSV format are read by `ceps.io.ren`.

## Package layout
| module | content |
|---|---|
| `ceps.hamiltonian` | `PairHamiltonian`: pair blocks, error bars, assembly, NPZ/HDF5 format (`docs/format.md`) |
| `ceps.descriptors` | physical pair descriptors from monomer orbitals |
| `ceps.models` | `PairBlockModel`: element-wise linear Delta-models, LOO error bars |
| `ceps.certificate` | `Certificate`: bound, statistical band, pair indicators, rankings, selection curves |
| `ceps.windows` | energy windows (Theorem 1), pair-only floor (Theorem 2), CT selection |
| `ceps.refine` | adaptive refinement with Doerfler marking |
| `ceps.attribution` | exact path identity for error attribution |
| `ceps.io` | PySCF reader, Ren/Chen/Liu reader, Q-Chem and TeraChem placeholders |
| `ceps.datasets.blend`, `ceps.reproduce` | the blend of the paper and its numbers |

`docs/theory.md` maps the equations and theorems of the paper to the code.

## Paper data and scripts
`paper/` holds the research scripts and our own data behind every figure and table of the
manuscript: the pentacene:tetracene blend (TDDFT and DIALECT), the amorphous pentacene test,
and the 4,000-molecule Y6 film (crystal TDDFT, film molecular dynamics, the autonomous
selection run and the final certificate). `paper/README.md` maps each figure and table to its
script and data and lists what is not included. The full raw Y6 archive (4.3 GB) is on Figshare,
https://doi.org/10.6084/m9.figshare.35502235 (see `data/y6/README.md`).

## Citation
Please cite the paper and the software (`CITATION.cff`). The Zenodo DOI will be added here
at the first release.

## Licence
MIT, see `LICENSE`.
