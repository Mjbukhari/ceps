# Changelog

## 0.2.0 (2026-12-20)
- Long-range excitonic couplings: `PairHamiltonian.le_couplings` holds LE-LE couplings between
  molecules outside the pair list, with their own error bars and scales. They enter the assembled
  Hamiltonian and add a fixed term to the certificate (`Certificate.fixed_bound`).
- `descriptors.transition_charge_couplings` and transition charges and transition-dipole ratios of
  every LE state in `monomer_properties`.
- The blend film includes scaled transition-charge couplings for all 4,609 molecule pairs outside the
  341-pair list (`BlendDataset.film(long_range=True)`, the default); `long_range=False` gives the
  pair-list-only film of 0.1.0. The tests reproduce the updated numbers of the manuscript.

## 0.1.0 (2026-12-20)
First release, accompanying the CEPS manuscript.
- Pair-block Hamiltonian with element error bars and a documented NPZ/HDF5 format.
- Physical pair descriptors from monomer reference orbitals (PySCF integrals).
- Linear Delta-models for all pair-block elements with leave-one-out error bars.
- First-order certificate, per-pair indicators, selection curves and distance baselines.
- Energy windows for CT truncation (pair-block, scalar and pair-only floors) and CT selection.
- Adaptive refinement loop with Doerfler marking; exact path identity for error attribution.
- PySCF reader (dimer TDA -> diabatic pair block), reader for the Ren, Chen and Liu format.
- Tests that reproduce the blend results of the paper from the raw TDDFT blocks.
- Q-Chem and TeraChem readers are placeholders (need sample outputs).
