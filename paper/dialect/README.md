# DIALECT test for CEPS (20 Dec 2026)

DIALECT 1.1.0 (dialect-rs/DIALECT-rs, LGPL-3.0), built from source; commit in dialect_commit.txt.
Parameters: ob2-1-1 Slater-Koster files (dftbparams/ob2, CC BY-SA 4.0), skfiles/split.
Level: FMO-LC-TDDFTB, 2 LE per monomer, 1 CT per ordered pair.

Local patch (dialect_local_patch.diff, not upstream):
- DIALECT_DUMP_H=1 writes exciton_hamiltonian.npy (Hartree, symmetric) and exciton_basis.txt
  (idx, LE/CT, hole monomer, electron monomer, state index, diagonal).
- DIALECT_CT_NEAR_ONLY=1 keeps CT states only for DIALECT "Pair"-type (non-ESD) monomer pairs.
- Cargo.toml: openblas-system instead of openblas-static.
Run: DIALECT_SRC_DIR=<src> DIALECT_DUMP_H=1 DIALECT_CT_NEAR_ONLY=1 dialect geometry.xyz (with dialect.toml here)

blend100/: his sheet1 blend (100 molecules, 341 pairs, rebuilt with run_pairs.build_sheet),
DIALECT Hamiltonian with near-pair CT (1026 = 200 LE + 826 CT over 413 pairs, contains all 341),
and ceps_pairblock_882.npz = the same restricted to his 341 pairs with CEPS structure (meV).
