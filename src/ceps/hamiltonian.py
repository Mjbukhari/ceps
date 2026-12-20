"""The CEPS pair-block Hamiltonian and its file format.

An LE/CT exciton Hamiltonian of an aggregate is stored as a sum of pair blocks.
Every interacting pair (A, B) owns one symmetric block of dimension ``2 * n_le + 2``
in the basis

    [LE_A(1) .. LE_A(n_le), LE_B(1) .. LE_B(n_le), CT_AB, CT_BA]

where ``CT_AB = HOMO_A -> LUMO_B`` is the configuration A+B- (hole on A, electron on B)
and ``CT_BA`` is A-B+. All energies are in meV.

Assembly (identical to the paper):

* LE site energies are the monomer energies plus the sum of two-body shifts
  ``block[LE_A, LE_A] - diag(e_A)`` over all pairs containing A (the same holds for the
  off-diagonal LE_A(1)-LE_A(2) coupling, which is a sum of pair contributions).
* Elements that couple A with B, and the CT block, are copied from the pair block.
* CT configurations of different pairs do not couple, unless explicit inter-pair
  CT-CT couplings (three-body hops) are supplied in ``ct_couplings``.
* Molecules outside the pair list carry no CT configurations, but their LE states can
  still couple through ``le_couplings`` (long-range excitonic couplings, e.g. scaled
  transition-charge couplings). Each of these carries its own error bar and scale.

Every element carries a worst-case error bar (``errors``) and a statistical scale
(``scales``). Computed (reference) blocks carry zero for both.

See ``docs/format.md`` for the on-disk layout.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

FORMAT_NAME = "ceps-pair-hamiltonian"
FORMAT_VERSION = 1


def block_labels(n_le: int) -> List[str]:
    """Basis labels of one pair block."""
    return ([f"LE_A{k + 1}" for k in range(n_le)] + [f"LE_B{k + 1}" for k in range(n_le)]
            + ["CT_AB", "CT_BA"])


@dataclass
class PairHamiltonian:
    """LE/CT Hamiltonian of an aggregate, stored as pair blocks with element error bars.

    Parameters
    ----------
    species : (n_sites,) array of str
        Molecule type of each site (e.g. ``"pentacene"``).
    le_energies : (n_sites, n_le) array
        Isolated-monomer LE excitation energies in meV.
    pairs : (n_pairs, 2) int array
        Site indices ``(i, j)`` with ``i < j``.
    blocks : (n_pairs, d, d) array, d = 2 n_le + 2
        Pair blocks in meV (see module docstring for the basis order).
    errors : (n_pairs, d, d) array, optional
        Worst-case element error bars (meV). Zero for computed blocks.
    scales : (n_pairs, d, d) array, optional
        Statistical element scales, e.g. leave-one-out RMS errors (meV).
    computed : (n_pairs,) bool array, optional
        True where the block comes from a reference calculation.
    pair_d_com, pair_d_atom : (n_pairs,) arrays, optional
        Centre-of-mass and nearest-atom distances of each pair (Angstrom).
    atom_xyz, atom_site, atom_symbol : optional
        Cartesian coordinates (Angstrom), owning site and element of every atom.
    ct_couplings : (n, 3) array, optional
        Inter-pair CT-CT couplings as rows ``(ct_row, ct_col, value_meV)`` in the global
        CT numbering returned by :meth:`ct_index` (row/col stored as floats).
    le_couplings : (n, 7) array, optional
        Long-range LE-LE couplings between molecules that are not a pair, as rows
        ``(site_i, site_j, state_k, state_l, value_meV, error_meV, scale_meV)``
        (indices stored as floats). They enter the certificate as fixed contributions.
    meta : dict
        Free-form provenance (method, basis, code, ...).
    """

    species: np.ndarray
    le_energies: np.ndarray
    pairs: np.ndarray
    blocks: np.ndarray
    errors: Optional[np.ndarray] = None
    scales: Optional[np.ndarray] = None
    computed: Optional[np.ndarray] = None
    pair_d_com: Optional[np.ndarray] = None
    pair_d_atom: Optional[np.ndarray] = None
    atom_xyz: Optional[np.ndarray] = None
    atom_site: Optional[np.ndarray] = None
    atom_symbol: Optional[np.ndarray] = None
    ct_couplings: Optional[np.ndarray] = None
    le_couplings: Optional[np.ndarray] = None
    meta: Dict = field(default_factory=dict)

    def __post_init__(self):
        self.species = np.asarray(self.species).astype(str)
        self.le_energies = np.atleast_2d(np.asarray(self.le_energies, float))
        if self.le_energies.shape[0] != len(self.species):
            self.le_energies = self.le_energies.reshape(len(self.species), -1)
        self.pairs = np.asarray(self.pairs, int).reshape(-1, 2)
        self.blocks = np.asarray(self.blocks, float).reshape(len(self.pairs), self.block_dim, self.block_dim)
        if np.any(self.pairs[:, 0] >= self.pairs[:, 1]):
            raise ValueError("pairs must be stored as (i, j) with i < j")
        if not np.allclose(self.blocks, self.blocks.transpose(0, 2, 1), atol=1e-8):
            raise ValueError("pair blocks must be symmetric")
        z = np.zeros_like(self.blocks)
        self.errors = z.copy() if self.errors is None else np.asarray(self.errors, float).reshape(z.shape)
        self.scales = z.copy() if self.scales is None else np.asarray(self.scales, float).reshape(z.shape)
        if self.computed is None:
            self.computed = ~np.any(self.errors > 0, axis=(1, 2))
        self.computed = np.asarray(self.computed, bool).reshape(len(self.pairs))
        self._pos = {(int(i), int(j)): n for n, (i, j) in enumerate(self.pairs)}
        if self.le_couplings is not None:
            self.le_couplings = np.asarray(self.le_couplings, float).reshape(-1, 7)
            for i, j in self.le_couplings[:, :2].astype(int):
                if i == j or (min(i, j), max(i, j)) in self._pos:
                    raise ValueError("le_couplings are for molecules outside the pair list")

    # ------------------------------------------------------------------ sizes and indices
    @property
    def n_sites(self) -> int:
        return len(self.species)

    @property
    def n_le(self) -> int:
        return self.le_energies.shape[1]

    @property
    def n_pairs(self) -> int:
        return len(self.pairs)

    @property
    def block_dim(self) -> int:
        return 2 * self.n_le + 2

    @property
    def n_le_states(self) -> int:
        return self.n_sites * self.n_le

    @property
    def dim(self) -> int:
        return self.n_le_states + 2 * self.n_pairs

    def pair_position(self, i: int, j: int) -> int:
        """Row of pair (i, j) in ``pairs`` (order of i, j does not matter)."""
        return self._pos[(min(i, j), max(i, j))]

    def le_index(self, site: int, k: int = 0) -> int:
        return site * self.n_le + k

    def ct_index(self) -> Dict[Tuple[int, int], int]:
        """Global index of every CT configuration: ``(donor, acceptor) -> index``.

        Pair n contributes CT (i, j) = i+j- at ``n_le_states + 2n`` and (j, i) at
        ``n_le_states + 2n + 1``.
        """
        out = {}
        for n, (i, j) in enumerate(self.pairs):
            out[(int(i), int(j))] = self.n_le_states + 2 * n
            out[(int(j), int(i))] = self.n_le_states + 2 * n + 1
        return out

    def global_indices(self, n: int) -> np.ndarray:
        """Global indices of the basis of pair block ``n`` (length ``block_dim``)."""
        i, j = self.pairs[n]
        a = [self.le_index(i, k) for k in range(self.n_le)]
        b = [self.le_index(j, k) for k in range(self.n_le)]
        return np.array(a + b + [self.n_le_states + 2 * n, self.n_le_states + 2 * n + 1])

    def ct_pair_blocks(self) -> List[np.ndarray]:
        """Global indices of the two CT configurations of every pair."""
        return [np.array([self.n_le_states + 2 * n, self.n_le_states + 2 * n + 1]) for n in range(self.n_pairs)]

    # ------------------------------------------------------------------ assembly
    def assemble(self) -> np.ndarray:
        """Full LE/CT Hamiltonian (meV), dimension ``n_sites * n_le + 2 * n_pairs``."""
        nl = self.n_le
        H = np.zeros((self.dim, self.dim))
        idx = np.arange(self.n_le_states)
        H[idx, idx] = self.le_energies.ravel()
        for n in range(self.n_pairs):
            i, j = self.pairs[n]
            B = self.blocks[n]
            g = self.global_indices(n)
            for blk, m in ((slice(0, nl), i), (slice(nl, 2 * nl), j)):
                sub = B[blk, blk] - np.diag(self.le_energies[m])
                ii = g[blk]
                H[np.ix_(ii, ii)] += sub
            for r in range(2 * nl + 2):
                for c in range(2 * nl + 2):
                    same = (r < nl and c < nl) or (nl <= r < 2 * nl and nl <= c < 2 * nl)
                    if not same:
                        H[g[r], g[c]] = B[r, c]
        if self.ct_couplings is not None and len(self.ct_couplings):
            for r, c, v in np.asarray(self.ct_couplings, float):
                r, c = int(r), int(c)
                H[r, c] = H[c, r] = v
        if self.le_couplings is not None and len(self.le_couplings):
            rows, cols = self.le_coupling_indices()
            H[rows, cols] = self.le_couplings[:, 4]
            H[cols, rows] = self.le_couplings[:, 4]
        return H

    def le_coupling_indices(self):
        """Global (row, col) indices of the long-range LE-LE couplings."""
        if self.le_couplings is None or not len(self.le_couplings):
            return np.zeros(0, int), np.zeros(0, int)
        L = self.le_couplings
        rows = L[:, 0].astype(int) * self.n_le + L[:, 2].astype(int)
        cols = L[:, 1].astype(int) * self.n_le + L[:, 3].astype(int)
        return rows, cols

    def site_energies(self) -> np.ndarray:
        """LE site energies including all pair shifts (n_sites, n_le), meV."""
        H = self.assemble()
        return np.diag(H)[: self.n_le_states].reshape(self.n_sites, self.n_le)

    def frenkel(self) -> np.ndarray:
        """The LE-only (Frenkel) block of the assembled Hamiltonian."""
        H = self.assemble()
        return H[: self.n_le_states, : self.n_le_states]

    # ------------------------------------------------------------------ editing
    def replace_block(self, n: int, block: np.ndarray, computed: bool = True,
                      errors: Optional[np.ndarray] = None, scales: Optional[np.ndarray] = None) -> None:
        """Replace pair block ``n`` (e.g. by a reference calculation)."""
        block = np.asarray(block, float)
        if not np.allclose(block, block.T, atol=1e-8):
            raise ValueError("block must be symmetric")
        self.blocks[n] = block
        self.errors[n] = 0.0 if errors is None else errors
        self.scales[n] = 0.0 if scales is None else scales
        self.computed[n] = computed

    def copy(self) -> "PairHamiltonian":
        kw = {}
        for k in self.__dataclass_fields__:
            v = getattr(self, k)
            kw[k] = v.copy() if hasattr(v, "copy") else v
        return PairHamiltonian(**kw)

    # ------------------------------------------------------------------ distances
    def distances(self) -> Dict[str, np.ndarray]:
        """Pair distances (Angstrom): stored values, or computed from coordinates."""
        if self.pair_d_com is not None and self.pair_d_atom is not None:
            return dict(com=np.asarray(self.pair_d_com), atom=np.asarray(self.pair_d_atom))
        if self.atom_xyz is None:
            raise ValueError("no stored distances and no coordinates")
        xyz, site = np.asarray(self.atom_xyz), np.asarray(self.atom_site)
        com, atom = [], []
        for i, j in self.pairs:
            A, B = xyz[site == i], xyz[site == j]
            com.append(np.linalg.norm(A.mean(0) - B.mean(0)))
            atom.append(np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1)).min())
        return dict(com=np.array(com), atom=np.array(atom))

    # ------------------------------------------------------------------ I/O
    _ARRAYS = ("species", "le_energies", "pairs", "blocks", "errors", "scales", "computed",
               "pair_d_com", "pair_d_atom", "atom_xyz", "atom_site", "atom_symbol", "ct_couplings", "le_couplings")

    def save(self, path: str) -> None:
        """Write to ``.npz`` or ``.h5``/``.hdf5`` (chosen by extension)."""
        import json
        data = {k: getattr(self, k) for k in self._ARRAYS if getattr(self, k) is not None}
        meta = dict(self.meta, format=FORMAT_NAME, format_version=FORMAT_VERSION, units="meV, Angstrom",
                    block_basis=block_labels(self.n_le))
        if str(path).endswith((".h5", ".hdf5")):
            import h5py
            with h5py.File(path, "w") as f:
                for k, v in data.items():
                    v = np.asarray(v)
                    if v.dtype.kind == "U":
                        v = v.astype("S")
                    f.create_dataset(k, data=v)
                f.attrs["meta"] = json.dumps(meta)
        else:
            np.savez_compressed(path, meta=np.array(json.dumps(meta)), **data)

    @classmethod
    def load(cls, path: str) -> "PairHamiltonian":
        import json
        if str(path).endswith((".h5", ".hdf5")):
            import h5py
            with h5py.File(path, "r") as f:
                data = {k: f[k][()] for k in f.keys()}
                meta = json.loads(f.attrs["meta"])
            for k in ("species", "atom_symbol"):
                if k in data:
                    data[k] = np.char.decode(np.asarray(data[k]).astype("S"), "utf-8")
        else:
            with np.load(path, allow_pickle=False) as z:
                data = {k: z[k] for k in z.files}
            meta = json.loads(str(data.pop("meta")))
        if meta.get("format") != FORMAT_NAME:
            raise ValueError(f"{path} is not a {FORMAT_NAME} file")
        for k in ("format", "format_version", "units", "block_basis"):
            meta.pop(k, None)
        return cls(meta=meta, **{k: data[k] for k in cls._ARRAYS if k in data})
