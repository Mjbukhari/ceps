"""Adaptive refinement: SOLVE - ESTIMATE - MARK - REFINE (paper, Section 2.6)."""
from __future__ import annotations

from typing import Callable, List, Optional

import numpy as np

from .certificate import Certificate
from .hamiltonian import PairHamiltonian


def dorfler_mark(eta: np.ndarray, theta: float) -> np.ndarray:
    """Smallest set of indices whose indicators sum to at least ``theta`` of the total."""
    order = np.argsort(-eta)
    s = np.cumsum(eta[order])
    n = int(np.argmax(s >= theta * s[-1])) + 1
    return order[:n]


def refine(ham: PairHamiltonian, compute_block: Callable[[int, int], np.ndarray], n_states: int = 3,
           per_step: int = 1, theta: Optional[float] = None, target: Optional[float] = None,
           max_steps: int = 50, rank_by: str = "certificate") -> List[dict]:
    """Refine ``ham`` in place by recomputing the pairs the certificate marks.

    ``compute_block(i, j)`` returns the reference block of pair (i, j) in meV, in the basis
    ``[LE_i..., LE_j..., CT_ij, CT_ji]`` (for example a wrapper around
    :func:`ceps.io.pyscf_dimer.pair_block`). Each step marks either the ``per_step``
    highest-ranked pairs or, if ``theta`` is given, a Doerfler set on eta_P. The loop stops
    when the bound of every target state is below ``target`` (meV), when no predicted pair
    is left, or after ``max_steps`` steps. The certificate is recomputed (new eigenvectors)
    after every step. Returns the history.
    """
    hist = []
    for step in range(max_steps + 1):
        cert = Certificate(ham, n_states)
        ent = dict(step=step, energies=cert.energies.tolist(), bound=cert.bound.tolist(),
                   band95=cert.band95 if len(cert.pairs) else 0.0, n_computed=int(ham.computed.sum()))
        hist.append(ent)
        if len(cert.pairs) == 0 or (target is not None and cert.bound.max() <= target) or step == max_steps:
            break
        if theta is not None:
            marked = dorfler_mark(cert.eta, theta)
        else:
            marked = cert.ranking(rank_by)[:per_step]
        ent["recomputed"] = []
        for q in marked:
            n = int(cert.pairs[q]); i, j = (int(x) for x in ham.pairs[n])
            ham.replace_block(n, compute_block(i, j), computed=True)
            ent["recomputed"].append((i, j))
    return hist
