# What CEPS computes

This is a short map from the paper to the code. Equation and theorem numbers refer to the
CEPS manuscript.

| paper | code |
|---|---|
| pair-block Hamiltonian, Eq. 1 | `ceps.PairHamiltonian.assemble` |
| descriptors (Computational details) | `ceps.descriptors.pair_descriptors` |
| Delta-models, LOO error bars | `ceps.PairBlockModel.fit`, `.error_bars` |
| first-order certificate, Eq. 9 | `ceps.Certificate.bound`, `.contributions` |
| statistical band and indicator, Eq. 11 | `ceps.Certificate.band95`, `.eta_statistical` |
| energy window, Theorem 1 | `ceps.energy_window` |
| pair-block floor, Eq. 12 | `energy_window(..., floor="pair")` |
| pair-only floor, Theorem 2 | `ceps.pair_only_floor`, `floor="pair_only"` |
| CT selection, Eq. 13 | `ceps.select_ct` |
| adaptive refinement, Theorem 5 | `ceps.refine`, `ceps.dorfler_mark` |
| path identity, Proposition 1 | `ceps.path_attribution` |

## The certificate in one line
For eigenvectors `x_k` of the cheap Hamiltonian and element error bars `eps_ij`,
`|lambda_k(H_hat) - lambda_k(H)| <= sum_ij |x_ki| |x_kj| eps_ij` to first order. Every
element belongs to one pair block, so the bound is a sum of pair contributions `eta_P`;
recomputing pair P at the reference level removes its term. CEPS recomputes the pairs with
the largest terms first.

## Selection curves
`Certificate.selection_curve(order)` keeps the eigenvectors fixed and subtracts the
contributions of the pairs in `order`, which is how the paper's Table 3 is computed. The
refinement loop `ceps.refine` instead recomputes the eigenvectors after each step.
