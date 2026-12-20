# Changelog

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
