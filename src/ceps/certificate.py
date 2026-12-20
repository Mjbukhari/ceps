"""The CEPS certificate: per-pair indicators and the first-order error bound.

For the eigenvectors x_k of the cheap Hamiltonian and element error bars eps_ij, the
first-order worst-case bound on state k (paper, Eq. 9) is

    |lambda_k(H_hat) - lambda_k(H)| <= sum_ij |x_ki| |x_kj| eps_ij = sum_P eta^wc_{P,k},

and the first-order variance with element scales s_e (Eq. 11) is

    sigma_k^2 = sum_e s_e^2 (c_ij x_ki x_kj)^2,   c = 1 on the diagonal, 2 off it.

Each element belongs to exactly one pair block, so both are sums over pairs. Recomputing a
pair removes its contribution. Long-range LE-LE couplings outside the pair list
(``PairHamiltonian.le_couplings``) add a fixed contribution that no pair recomputation removes. The paper ranks pairs by their largest contribution over
the target states (selection curves) and reports the number of pairs that carry a given
fraction of the summed indicator ``eta_P = sum_k eta^wc_{P,k}``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from .hamiltonian import PairHamiltonian


def _pair_terms(X: np.ndarray, g: np.ndarray, M: np.ndarray, squared: bool) -> np.ndarray:
    d = len(g)
    out = np.zeros(X.shape[1])
    Xg = X[g]
    for r in range(d):
        for c in range(r, d):
            m = M[r, c]
            if m == 0:
                continue
            fac = 1.0 if r == c else 2.0
            if squared:
                out += m ** 2 * (fac * Xg[r] * Xg[c]) ** 2
            else:
                out += fac * np.abs(Xg[r]) * np.abs(Xg[c]) * m
    return out


@dataclass
class Certificate:
    """First-order certificate of the ``n_states`` lowest states of a pair Hamiltonian.

    Attributes
    ----------
    energies : (n_states,) eigenvalues of the cheap Hamiltonian (meV)
    vectors : (dim, n_states) eigenvectors
    pairs : indices (rows of ``ham.pairs``) of the predicted pairs
    contributions : (n_pred, n_states) worst-case contribution of each predicted pair
    variances : (n_pred, n_states) variance contribution of each predicted pair
    """

    ham: PairHamiltonian
    n_states: int = 3

    def __post_init__(self):
        H = self.ham.assemble()
        w, V = np.linalg.eigh(H)
        self.energies = w[: self.n_states]
        self.vectors = V[:, : self.n_states]
        self.pairs = np.where(~self.ham.computed)[0]
        X = self.vectors
        self.contributions = np.array([_pair_terms(X, self.ham.global_indices(n), self.ham.errors[n], False)
                                       for n in self.pairs]).reshape(-1, self.n_states)
        self.variances = np.array([_pair_terms(X, self.ham.global_indices(n), self.ham.scales[n], True)
                                   for n in self.pairs]).reshape(-1, self.n_states)
        # fixed contributions of the long-range LE-LE couplings (not tied to any pair)
        rows, cols = self.ham.le_coupling_indices()
        self.fixed_bound = np.zeros(self.n_states)
        self.fixed_variance = np.zeros(self.n_states)
        if len(rows):
            err, scl = self.ham.le_couplings[:, 5], self.ham.le_couplings[:, 6]
            self.fixed_bound = (2 * np.abs(X[rows]) * np.abs(X[cols]) * err[:, None]).sum(0)
            self.fixed_variance = ((2 * X[rows] * X[cols]) ** 2 * (scl ** 2)[:, None]).sum(0)

    # ------------------------------------------------------------------ totals
    @property
    def bound(self) -> np.ndarray:
        """Worst-case first-order bound per state (meV)."""
        return self.contributions.sum(0) + self.fixed_bound

    @property
    def sigma(self) -> np.ndarray:
        return np.sqrt(self.variances.sum(0) + self.fixed_variance)

    @property
    def band95(self) -> float:
        """95% statistical band, 2 sigma of the least certain state (meV)."""
        return float(2 * self.sigma.max())

    @property
    def eta(self) -> np.ndarray:
        """Pair indicator summed over the target states, eta_P = sum_k eta^wc_{P,k}."""
        return self.contributions.sum(1)

    @property
    def eta_statistical(self) -> np.ndarray:
        """Statistical pair indicator of Eq. 11, sum_k of the variance contributions."""
        return self.variances.sum(1)

    # ------------------------------------------------------------------ rankings
    def ranking(self, by: str = "certificate", seed: Optional[int] = None) -> np.ndarray:
        """Order of the predicted pairs (positions into ``self.pairs``).

        ``by``: ``'certificate'`` (largest contribution to any target state first),
        ``'eta'`` (largest summed indicator first), ``'com'`` or ``'atom'`` (shortest
        centre-of-mass or nearest-atom distance first), or ``'random'``.
        """
        if by == "certificate":
            return np.array(sorted(range(len(self.pairs)), key=lambda q: -self.contributions[q].max()))
        if by == "eta":
            return np.array(sorted(range(len(self.pairs)), key=lambda q: -self.eta[q]))
        if by in ("com", "atom"):
            d = self.ham.distances()[by][self.pairs]
            return np.array(sorted(range(len(self.pairs)), key=lambda q: d[q]))
        if by == "random":
            return np.random.default_rng(seed).permutation(len(self.pairs))
        raise ValueError(by)

    def selection_curve(self, order: Sequence[int]):
        """Bound and band after recomputing the pairs of ``order`` one by one (static
        eigenvectors, as in the paper). Returns (bound[n], band95[n]) for n = 0..len(order)."""
        rem = self.bound.copy()
        var = self.variances.sum(0) + self.fixed_variance
        b, s = [rem.max()], [2 * np.sqrt(var.max())]
        for q in order:
            rem = rem - self.contributions[q]
            var = var - self.variances[q]
            b.append(rem.max())
            s.append(2 * np.sqrt(max(var.max(), 0.0)))
        return np.array(b), np.array(s)

    def pairs_for_fraction(self, order: Sequence[int], fraction: float) -> int:
        """Number of pairs, taken in ``order``, that carry ``fraction`` of sum_P eta_P."""
        s = np.cumsum(self.eta[np.asarray(order)])
        return int(np.argmax(s >= fraction * s[-1])) + 1

    def top_pairs(self, k: int, by: str = "eta") -> List[tuple]:
        """Site pairs (i, j) of the k highest-ranked predicted pairs."""
        return [tuple(int(x) for x in self.ham.pairs[self.pairs[q]]) for q in self.ranking(by)[:k]]
