"""Exact path identity for error attribution (paper, Proposition 1).

For an error part E_t and lambda_k(s) = lambda_k(H_hat - s E_t),

    lambda_k(H_hat) - lambda_k(H_hat - E_t) = int_0^1 x_k(s)^T E_t x_k(s) ds,

evaluated by Simpson's rule with three eigensolves.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def path_attribution(H_hat: np.ndarray, E_t: np.ndarray, states: Sequence[int] = (0, 1, 2)) -> np.ndarray:
    """Simpson estimate of lambda_k(H_hat) - lambda_k(H_hat - E_t) for each state."""
    vals = []
    for s in (0.0, 0.5, 1.0):
        _, V = np.linalg.eigh(H_hat - s * E_t)
        X = V[:, list(states)]
        vals.append(np.einsum("ik,ij,jk->k", X, E_t, X))
    return (vals[0] + 4 * vals[1] + vals[2]) / 6.0
