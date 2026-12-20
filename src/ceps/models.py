"""Linear Delta-models for the elements of a pair block, with element error bars.

Each of the independent elements of a pair block (21 for two LE states per molecule) is a
linear least-squares model in the descriptors of its own physics (paper, Computational
details):

* site energies: molecule-type/partner-type offsets, squared frontier overlaps, the exciton
  electrostatic shift and the dispersion sum;
* LE_1-LE_2 on one molecule: type offsets;
* excitonic couplings J: constant, transition-charge coupling, overlap products;
* LE-CT couplings: the amplitude-weighted overlap that moves the electron (e_s) or the hole
  (h_s), with type-dependent prefactors;
* CT energies: donor-acceptor type, hole-electron energy, charge-quadrupole energy;
* CT-CT coupling within a pair: type offsets and overlap products.

The worst-case error bar of an element is its largest leave-one-out (LOO) error over the
training pairs; its statistical scale is the LOO root-mean-square error.

Custom feature maps can be supplied: any callable ``features(r, c, desc, model)`` that
returns a 1-D feature vector.
"""
from __future__ import annotations

from typing import Callable, Dict, Hashable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

Element = Tuple[int, int]


def elements(n_le: int) -> List[Element]:
    """Independent elements (r <= c) of a pair block."""
    d = 2 * n_le + 2
    return [(r, c) for r in range(d) for c in range(r, d)]


def element_class(r: int, c: int, n_le: int = 2) -> str:
    """One of 'site', 'intra', 'J', 'LE-CT', 'E_CT', 'CT-CT'."""
    nle2 = 2 * n_le
    if r == c:
        return "site" if r < nle2 else "E_CT"
    if r < nle2 and c < nle2:
        return "intra" if (r < n_le) == (c < n_le) else "J"
    if r < nle2:
        return "LE-CT"
    return "CT-CT"


def acene_features(r: int, c: int, d: Mapping, model: "PairBlockModel") -> np.ndarray:
    """Feature map of the paper's blend model (see module docstring)."""
    n = model.n_le
    A, B = d["species_A"], d["species_B"]
    oh = model.type_onehot
    own = (lambda i: (A, B) if i < n else (B, A))
    s2 = d["S_hh"] ** 2 + d["S_ll"] ** 2
    cab, cba = 2 * n, 2 * n + 1
    if r == c and r < 2 * n:
        return np.r_[oh(*own(r)), s2, d["shift_A"] if r < n else d["shift_B"], d["disp"]]
    if r == c == cab:
        return np.r_[oh(A, B), d["Vhe_AB"], d["Vq_AB"]]
    if r == c == cba:
        return np.r_[oh(B, A), d["Vhe_BA"], d["Vq_BA"]]
    if r < 2 * n and c < 2 * n and (r < n) == (c < n):
        return np.r_[oh(*own(r))]
    if r < 2 * n and c < 2 * n:
        return np.r_[1.0, d["Jc"], d["S_hh"] * d["S_ll"], d["S_hl"] * d["S_lh"]]
    if r < 2 * n:
        s = r % n
        if r < n:
            x = d["e_A"][s] if c == cab else d["h_A"][s]
        else:
            x = d["h_B"][s] if c == cab else d["e_B"][s]
        return x * oh(*own(r))
    return np.r_[oh(A, B), d["S_hh"] * d["S_ll"], d["S_hl"] * d["S_lh"]]


class PairBlockModel:
    """Element-wise linear models for pair blocks.

    Parameters
    ----------
    species : sequence of str
        Molecule types, in a fixed order (sets the type one-hot columns).
    n_le : int
        LE states per molecule.
    features : callable
        ``features(r, c, desc, model) -> vector``; default :func:`acene_features`.
    """

    def __init__(self, species: Sequence[str], n_le: int = 2, features: Callable = acene_features):
        self.species = [str(s) for s in species]
        self.n_le = n_le
        self.features = features
        self.elements = elements(n_le)
        self.weights: Dict[Element, np.ndarray] = {}
        self._train: Dict[Hashable, Tuple[Mapping, np.ndarray]] = {}

    @property
    def block_dim(self) -> int:
        return 2 * self.n_le + 2

    def type_onehot(self, a: str, b: str) -> np.ndarray:
        """One-hot of the ordered type pair (own, partner)."""
        k = len(self.species)
        v = np.zeros(k * k)
        v[self.species.index(str(a)) * k + self.species.index(str(b))] = 1.0
        return v

    # ------------------------------------------------------------------ fitting
    @staticmethod
    def _lstsq(X, y):
        return np.linalg.lstsq(np.asarray(X), np.asarray(y), rcond=None)[0]

    def _fit_element(self, e: Element, keys) -> np.ndarray:
        X = [self.features(*e, self._train[k][0], self) for k in keys]
        y = [self._train[k][1][e] for k in keys]
        return self._lstsq(X, y)

    def fit(self, descriptors: Mapping[Hashable, Mapping], blocks: Mapping[Hashable, np.ndarray]) -> "PairBlockModel":
        """Fit on reference pairs. ``blocks`` in meV, keyed like ``descriptors``."""
        self._train = {k: (descriptors[k], np.asarray(blocks[k], float)) for k in blocks}
        keys = sorted(self._train)
        self.weights = {e: self._fit_element(e, keys) for e in self.elements}
        return self

    @property
    def training_keys(self) -> List[Hashable]:
        return sorted(self._train)

    def predict(self, desc: Mapping, weights: Optional[Dict[Element, np.ndarray]] = None) -> np.ndarray:
        """Predicted pair block (meV)."""
        W = self.weights if weights is None else weights
        B = np.zeros((self.block_dim, self.block_dim))
        for e in self.elements:
            B[e] = B[e[::-1]] = self.features(*e, desc, self) @ W[e]
        return B

    # ------------------------------------------------------------------ errors
    def loo_errors(self) -> Dict[Element, np.ndarray]:
        """Signed leave-one-out errors (prediction - reference) of every element, meV."""
        keys = self.training_keys
        out = {e: [] for e in self.elements}
        for k in keys:
            rest = [t for t in keys if t != k]
            d, ref = self._train[k]
            for e in self.elements:
                w = self._fit_element(e, rest)
                out[e].append(float(self.features(*e, d, self) @ w - ref[e]))
        return {e: np.array(v) for e, v in out.items()}

    def error_bars(self, loo: Optional[Dict[Element, np.ndarray]] = None):
        """Worst-case bars (max |LOO|) and statistical scales (LOO RMS), each (d, d)."""
        loo = self.loo_errors() if loo is None else loo
        eps = np.zeros((self.block_dim, self.block_dim))
        rms = np.zeros_like(eps)
        for (r, c), v in loo.items():
            eps[r, c] = eps[c, r] = np.max(np.abs(v))
            rms[r, c] = rms[c, r] = np.sqrt(np.mean(v ** 2))
        return eps, rms

    def test_errors(self, descriptors: Mapping, blocks: Mapping) -> Dict[Element, np.ndarray]:
        """Signed errors on held-out pairs, meV."""
        out = {e: [] for e in self.elements}
        for k in sorted(blocks):
            P = self.predict(descriptors[k])
            for e in self.elements:
                out[e].append(float(P[e] - blocks[k][e]))
        return {e: np.array(v) for e, v in out.items()}

    def class_summary(self, errors: Dict[Element, np.ndarray]) -> Dict[str, Dict[str, float]]:
        """Mean and largest absolute error per element class."""
        cl: Dict[str, List[float]] = {}
        for e, v in errors.items():
            cl.setdefault(element_class(*e, self.n_le), []).extend(np.abs(v).tolist())
        return {c: dict(mae=float(np.mean(v)), max=float(np.max(v))) for c, v in cl.items()}
