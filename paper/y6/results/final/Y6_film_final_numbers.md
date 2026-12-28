# Y6 film (4,000 molecules): final certificate numbers

Dec 24, 2026. Source data: Unity run 3622342 (48 film-pair TDDFT, 152 film-molecule TDDFT, CAM-B3LYP ω=0.10/6-31G/TDA, 12 dimer roots, 4 monomer states), re-diabatized with multi-channel CT references (extract in y6-results/unity_extract/). Film Hamiltonian dimension 40,910 (4,000 molecules × 2 LE + 16,455 pairs × 2 CT). No new calculations after the Unity run.

## Lowest states

| State | Energy | Window (rigorous residual) | First-order | Character | Status |
|---|---|---|---|---|---|
| 1 | 1.495 eV | ±40 meV (39.6) | 17 meV (17.4) | dark LE on twisted molecule 3862 (end-group twist 82°) | certified, all 8 neighbour pairs measured, 0 dominant unmeasured elements |
| 2 | 1.599 eV | ±620 meV (≈400 meV with empirical untwisted-class caps, not rigorous) | 177 meV | CT between molecules 2012 and 2013 (pair 8799, CT weight 0.91) | not converged |
| 3 | 1.649 eV | ±1,975 meV | 1,694 meV | LE on twisted molecule 2886 (twist 49°, weight 0.91) | not converged |

Earlier (Unity run, single-channel blocks, fixed fold): state 1 1.504 eV ±323, state 2 ±612.

## How state 1 reached ±40 meV
- Pair blocks: 4 LE per monomer + one channel-optimized CT per direction (hole in HOMO−2..HOMO, electron in LUMO..LUMO+2), Löwdin orthogonalized. CT capture 0.46–0.78 → 0.95–0.98 on the crystal pairs.
- S3/S4 folded in by Löwdin partitioning at the state's own energy λ (fixed point), H_eff(λ) = H_PP − H_PQ (H_QQ − λ)⁻¹ H_QP, with the exact slope bound ‖Σ(λ)−Σ(λ_ref)‖ ≤ ‖V‖²|λ−λ_ref| / ((q−λ)(q−λ_ref)) added to every measured element over the state's window.
- Measured elements: numerical bar 1 meV (crystal recheck reproduced energies to 0.005 meV; Davidson tolerance 1e-5 Eh).
- Rigour rule (dominant/tail): every unmeasured element with weight |x_i||x_j| ≥ 10⁻³ must be measured; the rest get hard caps (CT 662, neighbour shift 198, J 62, LE-CT 145, S1-S2 72, CT-CT 4, site 527 meV; largest errors seen on film data). Window = ‖E|x|‖₂ (Theorem 4 residual), deterministic relative to the pair-built Hamiltonian.
- All 8 pairs of 3862 reproduce their dimer's lowest TDDFT state within 1 meV.

## Why states 2 and 3 stay wide
- State 2: 13 neighbour pairs of 2012/2013 have no TDDFT (pairs 8729, 8734, 8786, 8793, 8794, 8796, 8797, 8798, 8800, 8801, 8802, 8803, 8804); their neighbour-shift caps dominate. Measuring all 13 would give about ±115 meV. Pair 8799's own block also misses its dimer's lowest state (1.536 eV dimer vs 1.602 eV block); the dimer spectrum alone bounds that state's coupling to the block only by ~230 meV (trace/Frobenius sum rule), so it cannot be inserted with a tight bar.
- State 3: none of 2886's 7 neighbour pairs is measured (9121, 9134, 9141, 9187, 12364, 12384, 12395). Measuring them gives about ±760 meV; more pairs beyond that are needed.
- A neighbour-shift model from each molecule's own TDDFT excitation charges (+ Thole induction, GFN2 neighbour charges) has leave-one-out error up to 101 meV (89 meV untwisted only): close-contact shifts are short-range, so it cannot replace pair TDDFT.

## Pair-block completeness check (finding)
13 of the 48 measured pair blocks miss their dimer's lowest TDDFT state (dimer lowest below block lowest by):
6676 261, 5022 217, 16443 212, 4618 131, 4268 120, 8799 66, 1562 56, 8719 54, 16015 33, 7419 24, 3404 21, 6683 18, 4250 13 meV.
Likely a second CT channel (e.g. molecule 921 has HOMO and HOMO−1 5 meV apart). The extract's "spectrum error" (block state to nearest dimer state) does not detect this; completeness must also be checked dimer → block. State 1's pairs are unaffected.

## Other pair notes
- 9 pairs have one CT direction with capture < 0.3: that CT lies above all 12 computed dimer roots, far above the window, and is correctly left out.
- Crystal recheck: 0.17 meV (monomers), 0.005 meV (pairs).

## Files
- Data: y6-results/unity_extract/ (film_pair_blocks_mc.json, film_monomers_full.json)
- Scripts: y6-offline/ (certify_mc.py: final certificate; rank_pairs.py: pair ranking/projections; exshift*.py: shift models; emp_class.py: empirical caps)
