"""Energy windows for CT truncation (paper, Theorems 1 and 2) and CT selection.

Split the configurations into a kept space K (all LE configurations plus selected CT
configurations) and omitted CT configurations Q,

    H = [[H_KK, W], [W^T, H_QQ]].

For any symmetric D <= H_QQ and S_D(l) = H_KK - W (D - l)^-1 W^T, every eigenvalue with
lambda_k(H) < lambda_min(D) obeys

    l_k <= lambda_k(H) <= theta_k,   l_k = unique root of lambda_k(S_D(l)) - l,

with theta_k the eigenvalues of H_KK. Floors D:

* ``'pair'``  (Eq. 12): D = blockdiag_P(C_P) - mu I, mu >= ||E_QQ||_2, with C_P the CT block
  of pair P and E_QQ the CT-CT coupling between different pairs. Exact (l_k = lambda_k)
  when CT configurations of different pairs do not couple;
* ``'scalar'``: D = c I with c = lambda_min(H_QQ);
* ``'pair_only'`` (Theorem 2): D = c* I with c* = sup{x : rho(M(x)) < 1}, computed from pair
  blocks and inter-pair couplings only;
* a number c (D = c I) or an explicit matrix D.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Union

import numpy as np
import scipy.linalg as sla


@dataclass
class WindowResult:
    lower: np.ndarray        # l_k
    upper: np.ndarray        # theta_k
    theta: np.ndarray        # all eigenvalues of H_KK
    U: np.ndarray            # eigenvectors of H_KK
    mu: float = 0.0
    floor_min: float = np.nan

    @property
    def width(self) -> np.ndarray:
        return self.upper - self.lower


def _block_split(HQ: np.ndarray, sizes: Sequence[int]):
    pos = np.cumsum([0] + list(sizes))
    Dm = np.zeros_like(HQ)
    for a, b in zip(pos[:-1], pos[1:]):
        Dm[a:b, a:b] = HQ[a:b, a:b]
    return Dm, HQ - Dm, pos


def pair_only_floor(HQ: np.ndarray, sizes: Sequence[int], tol: float = 1e-9) -> float:
    """Theorem 2: largest x below every lambda_min(C_P) with rho(M(x)) < 1, where
    M_PR(x) = ||(C_P - x)^-1/2 E_PR (C_R - x)^-1/2||_2. Uses pair blocks and the
    inter-pair couplings only (never diagonalizes H_QQ)."""
    Dm, E, pos = _block_split(np.asarray(HQ, float), sizes)
    blocks = [Dm[a:b, a:b] for a, b in zip(pos[:-1], pos[1:])]
    lmin = min(np.linalg.eigvalsh(C)[0] for C in blocks)
    if not np.any(E):
        return float(lmin)

    def rho(x):
        R = []
        for C in blocks:
            w, V = np.linalg.eigh(C)
            R.append(V @ np.diag((w - x) ** -0.5) @ V.T)
        n = len(blocks)
        M = np.zeros((n, n))
        for p in range(n):
            for r in range(n):
                Epr = E[pos[p]:pos[p + 1], pos[r]:pos[r + 1]]
                if np.any(Epr):
                    M[p, r] = np.linalg.norm(R[p] @ Epr @ R[r], 2)
        return float(np.max(np.abs(np.linalg.eigvals(M))))

    hi = lmin - tol
    if rho(hi) < 1:
        return float(hi)
    span = 1.0
    lo = lmin - span
    while rho(lo) >= 1:
        span *= 2
        lo = lmin - span
    while hi - lo > tol * max(1.0, abs(lmin)):
        m = 0.5 * (lo + hi)
        if rho(m) < 1:
            lo = m
        else:
            hi = m
    return float(lo)


def energy_window(H: np.ndarray, kept: Sequence[int], omitted_blocks: Sequence[Sequence[int]],
                  states: Sequence[int] = (0, 1, 2), floor: Union[str, float, np.ndarray] = "pair",
                  mu: Optional[float] = None, tol: float = 1e-9) -> WindowResult:
    """Window [l_k, theta_k] for the eigenvalues ``states`` of ``H`` (Theorem 1).

    ``omitted_blocks`` lists the omitted CT configurations grouped by pair (global
    indices). ``mu`` overrides ||E_QQ||_2 for the pair floor.
    """
    H = np.asarray(H, float)
    K = list(kept)
    sizes = [len(b) for b in omitted_blocks]
    Q = [int(i) for b in omitted_blocks for i in b]
    HKK = H[np.ix_(K, K)]
    th, U = np.linalg.eigh(HKK)
    states = list(states)
    if not Q:
        return WindowResult(th[states].copy(), th[states].copy(), th, U)
    W = H[np.ix_(K, Q)]
    HQ = H[np.ix_(Q, Q)]
    mu_used = 0.0
    if isinstance(floor, str) and floor == "pair":
        Dm, E, pos = _block_split(HQ, sizes)
        mu_used = (np.linalg.norm(E, 2) if np.any(E) else 0.0) if mu is None else float(mu)
        Vd = np.zeros_like(HQ); d = np.zeros(len(Q))
        for a, b in zip(pos[:-1], pos[1:]):
            w, v = np.linalg.eigh(Dm[a:b, a:b]); Vd[a:b, a:b] = v; d[a:b] = w
        Wr, d = W @ Vd, d - mu_used
    else:
        if isinstance(floor, str) and floor == "scalar":
            c = np.linalg.eigvalsh(HQ)[0]
        elif isinstance(floor, str) and floor == "pair_only":
            c = pair_only_floor(HQ, sizes)
        elif np.ndim(floor) == 0:
            c = float(floor)
        else:
            w, v = np.linalg.eigh(np.asarray(floor, float))
            Wr, d = W @ v, w
            c = None
        if c is not None:
            Wr, d = W, np.full(len(Q), c)
    lower = []
    for k in states:
        def f(l):
            S = HKK - (Wr / (d - l)) @ Wr.T
            return sla.eigh(S, eigvals_only=True, subset_by_index=[k, k])[0] - l
        hi = min(th[k], d.min() - 1e-6)
        if f(hi) >= 0:
            lower.append(hi); continue
        span = 1000.0
        lo = th[k] - span
        while f(lo) <= 0:
            span *= 2; lo = th[k] - span
        while hi - lo > tol:
            m = 0.5 * (lo + hi)
            if f(m) > 0:
                lo = m
            else:
                hi = m
        lower.append(lo)
    return WindowResult(np.array(lower), th[states].copy(), th, U, mu_used, float(d.min()))


def selection_scores(H, kept, omitted_blocks, window: WindowResult, states=(0, 1, 2),
                     denominators: str = "block") -> np.ndarray:
    """Second-order score of every omitted pair block, sum over its configurations of
    sum_k (W^T u_k)_q^2 / (d_q - theta_k).

    ``denominators='block'`` (default) uses the eigenbasis of each CT block, as in Eq. 13 of
    the paper; ``'diagonal'`` uses d_q = H_qq and the raw couplings. On the pair-list-only blend
    of version 0.1.0 both gave the same windows; with long-range couplings they pick slightly
    different pairs (0.82 against 0.81 meV with 140 kept CT configurations).
    """
    K = list(kept); Q = [int(i) for b in omitted_blocks for i in b]
    Wm = H[np.ix_(K, Q)]
    pos = np.cumsum([0] + [len(b) for b in omitted_blocks])
    if denominators == "block":
        HQ = H[np.ix_(Q, Q)]
        Vd = np.zeros_like(HQ); d = np.zeros(len(Q))
        for a, b in zip(pos[:-1], pos[1:]):
            w, v = np.linalg.eigh(HQ[a:b, a:b]); Vd[a:b, a:b] = v; d[a:b] = w
        Wm = Wm @ Vd
    else:
        d = np.diag(H)[Q]
    s = np.zeros(len(Q))
    for k in states:
        s += (Wm.T @ window.U[:, k]) ** 2 / (d - window.theta[k])
    return np.array([s[a:b].sum() for a, b in zip(pos[:-1], pos[1:])])


def select_ct(H: np.ndarray, le_indices: Sequence[int], ct_blocks: Sequence[Sequence[int]],
              states: Sequence[int] = (0, 1, 2), tau: float = 0.5, per_step: int = 5,
              floor: str = "pair", compare_scalar: bool = False, denominators: str = "block",
              max_steps: Optional[int] = None) -> List[dict]:
    """CT selection (paper, 'CT selection'): start from the LE space and move the
    ``per_step`` highest-scoring pair blocks into K until the widest window is <= ``tau``.

    Returns one log entry per step with the window width (and the scalar-floor width if
    ``compare_scalar``). The exact eigenvalues are not needed and not computed.
    """
    H = np.asarray(H, float)
    keep: List[int] = []
    rest = list(range(len(ct_blocks)))
    log = []
    step = 0
    while rest:
        K = list(le_indices) + [i for b in keep for i in ct_blocks[b]]
        Qb = [ct_blocks[b] for b in rest]
        win = energy_window(H, K, Qb, states, floor)
        ent = dict(n_ct=len(K) - len(le_indices), kept_pairs=list(keep), lower=win.lower.tolist(),
                   upper=win.upper.tolist(), width=float(win.width.max()), mu=win.mu)
        if compare_scalar:
            ws = energy_window(H, K, Qb, states, "scalar")
            ent.update(lower_scalar=ws.lower.tolist(), width_scalar=float(ws.width.max()))
        log.append(ent)
        step += 1
        if ent["width"] <= tau or (max_steps is not None and step >= max_steps):
            break
        sb = selection_scores(H, K, Qb, win, states, denominators)
        for i in sorted(np.argsort(sb)[::-1][:per_step], reverse=True):
            keep.append(rest.pop(i))
    return log
