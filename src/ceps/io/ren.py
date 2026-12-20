"""Reader for the aggregate Hamiltonians of Ren, Chen and Liu (JPCL 2025).

Data: https://doi.org/10.6084/m9.figshare.28012238.v1 (TeraChem wB97X-D3/6-31G*).
For each aggregate set (e.g. ``oPrTet`` = perylene tetramers) the files are

* ``<prefix>-pred-h.csv``: Hamiltonians predicted by the published network,
* ``<prefix>-targ-h.csv``: the wB97X-D3 reference Hamiltonians,
* ``<prefix>.h5``: MDTraj geometries (``coordinates`` in nm, converted to Angstrom).

The CSV files are in long form: two label columns, then one column per configuration
(energies in meV). Labels are ``"ke(1)"`` for the LE state of monomer k and ``"a+b-"``
for the CT configuration with the hole on a and the electron on b. Only the upper or lower
triangle may be listed; the matrix is symmetrized on reading.

The reference Hamiltonians carry a per-configuration sign gauge different from the
predictions. Eigenvalues are unaffected; element-wise comparisons need
:func:`align_signs` first.
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..hamiltonian import PairHamiltonian

_CT = re.compile(r"^(\d+)\+(\d+)-$")
_CT2 = re.compile(r"^(\d+)-(\d+)\+$")
_LE = re.compile(r"^(\d+)e\((\d+)\)$")


def parse_label(label: str) -> Tuple[str, Tuple[int, int]]:
    """``('LE', (site, state))`` or ``('CT', (donor, acceptor))``, 0-based sites."""
    m = _LE.match(label)
    if m:
        return "LE", (int(m.group(1)) - 1, int(m.group(2)) - 1)
    m = _CT.match(label)
    if m:
        return "CT", (int(m.group(1)) - 1, int(m.group(2)) - 1)
    m = _CT2.match(label)
    if m:
        return "CT", (int(m.group(2)) - 1, int(m.group(1)) - 1)
    raise ValueError(f"unknown state label {label!r}")


def _label_key(label: str):
    kind, (a, b) = parse_label(label)
    return (0, a, b) if kind == "LE" else (1, min(a, b), max(a, b), 0 if a < b else 1)


def read_csv_hamiltonians(path: str):
    """Labels (sorted: LE by site, then CT by pair) and an array (n_conf, n, n) in meV."""
    import pandas as pd
    d = pd.read_csv(path)
    a, b = d.columns[0], d.columns[1]
    labels = sorted(set(d[a]) | set(d[b]), key=_label_key)
    idx = {l: i for i, l in enumerate(labels)}
    vals = d.iloc[:, 2:].to_numpy(float)
    n, N = len(labels), vals.shape[1]
    H = np.zeros((N, n, n))
    filled = np.zeros((n, n), bool)
    for r, (la, lb) in enumerate(zip(d[a], d[b])):
        i, j = idx[la], idx[lb]
        H[:, i, j] = vals[r]
        filled[i, j] = True
    for i in range(n):
        for j in range(n):
            if filled[i, j] and not filled[j, i]:
                H[:, j, i] = H[:, i, j]
    return labels, H


@dataclass
class RenAggregates:
    """One aggregate set: predicted and reference Hamiltonians and geometries."""

    labels: List[str]
    predicted: Optional[np.ndarray]
    reference: Optional[np.ndarray]
    coordinates: Optional[np.ndarray] = None

    @property
    def n_conf(self) -> int:
        return (self.predicted if self.predicted is not None else self.reference).shape[0]

    @property
    def n_sites(self) -> int:
        return 1 + max(max(parse_label(l)[1]) if parse_label(l)[0] == "CT" else parse_label(l)[1][0]
                       for l in self.labels)

    def pairs(self) -> List[Tuple[int, int]]:
        return list(itertools.combinations(range(self.n_sites), 2))

    def pair_mask(self, pair: Tuple[int, int]) -> np.ndarray:
        """Elements whose two configurations both live on the molecules of ``pair``
        (the pair block, LE diagonals included)."""
        def sites(l):
            k, (a, b) = parse_label(l)
            return {a} if k == "LE" else {a, b}
        s = set(pair)
        inp = np.array([sites(l) <= s for l in self.labels])
        return inp[:, None] & inp[None, :]

    def to_pair_hamiltonian(self, conf: int, which: str = "predicted", species: str = "molecule") -> PairHamiltonian:
        """Convert one configuration to a :class:`PairHamiltonian` (one LE state per site).

        LE diagonals are taken as monomer energies (no pair shifts) and couplings between
        CT configurations of different pairs are kept as ``ct_couplings``.
        """
        H = (self.predicted if which == "predicted" else self.reference)[conf]
        pos = {parse_label(l): i for i, l in enumerate(self.labels)}
        nS = self.n_sites
        le = np.array([H[pos[("LE", (m, 0))], pos[("LE", (m, 0))]] for m in range(nS)])
        prs = np.array(self.pairs())
        blocks = []
        for i, j in prs:
            g = [pos[("LE", (i, 0))], pos[("LE", (j, 0))], pos[("CT", (i, j))], pos[("CT", (j, i))]]
            blocks.append(H[np.ix_(g, g)])
        ham = PairHamiltonian(species=[species] * nS, le_energies=le[:, None], pairs=prs, blocks=np.array(blocks))
        cti = ham.ct_index()
        rows = []
        ct_labels = [(k, v) for k, v in pos.items() if k[0] == "CT"]
        for (ka, a), (kb, b) in itertools.combinations(ct_labels, 2):
            if {*ka[1]} == {*kb[1]}:
                continue
            if H[a, b] != 0:
                rows.append((cti[ka[1]], cti[kb[1]], H[a, b]))
        if rows:
            ham.ct_couplings = np.array(rows, float)
        if self.coordinates is not None:
            X = self.coordinates[conf].reshape(nS, -1, 3)
            ham.atom_xyz = X.reshape(-1, 3)
            ham.atom_site = np.repeat(np.arange(nS), X.shape[1])
        return ham


def read_aggregates(directory: str, prefix: str, coordinates: bool = True) -> RenAggregates:
    """Read ``<prefix>-pred-h.csv``, ``<prefix>-targ-h.csv`` and ``<prefix>.h5`` (if present)."""
    import os
    pred = targ = None
    labels = None
    fp = os.path.join(directory, f"{prefix}-pred-h.csv")
    ft = os.path.join(directory, f"{prefix}-targ-h.csv")
    if os.path.exists(fp):
        labels, pred = read_csv_hamiltonians(fp)
    if os.path.exists(ft):
        lt, targ = read_csv_hamiltonians(ft)
        if labels is not None and lt != labels:
            raise ValueError("predicted and reference files list different states")
        labels = lt
    X = None
    fh = os.path.join(directory, f"{prefix}.h5")
    if coordinates and os.path.exists(fh):
        import h5py
        with h5py.File(fh, "r") as f:
            X = np.asarray(f["coordinates"][:], float)
            unit = f["coordinates"].attrs.get("units", b"nanometers")
        if (unit.decode() if isinstance(unit, bytes) else str(unit)).startswith("nano"):
            X = X * 10.0                                  # MDTraj files store nm; CEPS uses Angstrom
    return RenAggregates(labels=labels, predicted=pred, reference=targ, coordinates=X)


def lowest_error(A: np.ndarray, B: np.ndarray, k: int = 3) -> np.ndarray:
    """Per-configuration lowest-k error, max_{i<=k} |lambda_i(A) - lambda_i(B)| (meV)."""
    return np.abs(np.linalg.eigvalsh(A)[..., :k] - np.linalg.eigvalsh(B)[..., :k]).max(-1)


def align_signs(H: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Flip state signs of each configuration of ``H`` (brute force over +-1 per state, first
    state fixed) to best match ``ref`` element-wise. For small aggregates only."""
    H = np.array(H, float)
    n = H.shape[-1]
    signs = np.array(list(itertools.product([1, -1], repeat=n - 1)))
    signs = np.hstack([np.ones((len(signs), 1)), signs])
    out = np.empty_like(H)
    for c in range(H.shape[0]):
        best, bs = None, np.inf
        for s in signs:
            v = np.abs(s[:, None] * H[c] * s[None, :] - ref[c]).sum()
            if v < bs:
                best, bs = s, v
        out[c] = best[:, None] * H[c] * best[None, :]
    return out
