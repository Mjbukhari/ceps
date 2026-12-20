"""Monomer reference data: orbitals and TDA amplitudes of one molecule."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class Monomer:
    """Orbitals and TDA excited states of a monomer at a given geometry.

    Attributes
    ----------
    atoms : list of (symbol, (x, y, z)) in Angstrom
    basis : basis-set name (s/p basis sets only for rotation)
    C : (nao, nmo) MO coefficients
    occ : (nmo,) bool, occupied orbitals
    e : (n_le,) LE excitation energies in Hartree
    X : (n_le, nocc, nvir) normalized TDA amplitudes
    """

    atoms: List[Tuple[str, Tuple[float, float, float]]]
    basis: str
    C: np.ndarray
    occ: np.ndarray
    e: np.ndarray
    X: np.ndarray

    @property
    def homo(self) -> int:
        return int(np.where(self.occ)[0][-1])

    @property
    def nao(self) -> int:
        return self.C.shape[0]

    @property
    def n_le(self) -> int:
        return len(self.e)

    @property
    def xyz(self) -> np.ndarray:
        return np.array([a[1] for a in self.atoms], float)

    def save(self, path: str) -> None:
        sym = np.array([a[0] for a in self.atoms])
        np.savez(path, C=self.C, occ=self.occ, e=self.e, X=self.X, symbols=sym, xyz=self.xyz,
                 basis=np.array(self.basis), homo=np.array(self.homo), nao=np.array(self.nao))

    @classmethod
    def from_npz(cls, path: str, atoms=None, basis=None) -> "Monomer":
        """Read a monomer file. Files written by the paper's pair code store no atoms;
        pass ``atoms`` and ``basis`` for those."""
        d = dict(np.load(path))
        if atoms is None:
            atoms = [(str(s), tuple(x)) for s, x in zip(d["symbols"], d["xyz"])]
        if basis is None:
            basis = str(d["basis"])
        X = np.asarray(d["X"], float)
        X /= np.linalg.norm(X.reshape(len(X), -1), axis=1)[:, None, None]
        return cls(atoms=atoms, basis=basis, C=np.asarray(d["C"], float), occ=np.asarray(d["occ"], bool),
                   e=np.asarray(d["e"], float), X=X)


def canonical_signs(C: np.ndarray, X: np.ndarray):
    """Fix the arbitrary signs of MOs and TDA states, so every calculation of the same
    molecule uses the same gauge (convention of the paper, tag ``canon2``)."""
    C = C.copy(); X = X.copy()
    w = np.random.default_rng(12345).standard_normal(C.shape[0])
    s = np.sign(w @ C); s[s == 0] = 1
    C *= s
    nocc = X.shape[1]
    X *= s[:nocc][None, :, None] * s[nocc:nocc + X.shape[2]][None, None, :]
    wx = np.random.default_rng(54321).standard_normal(X[0].size)
    for k in range(len(X)):
        X[k] *= np.sign(wx @ X[k].ravel()) or 1
    return C, X


def kabsch(ref_xyz: np.ndarray, target_xyz: np.ndarray):
    """Rotation R and translation t with ``target = ref @ R.T + t``; returns (R, t, rms)."""
    A = ref_xyz - ref_xyz.mean(0)
    B = target_xyz - target_xyz.mean(0)
    U, _, Vt = np.linalg.svd(B.T @ A)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    rms = float(np.sqrt(((A @ R.T - B) ** 2).sum(1).mean()))
    return R, target_xyz.mean(0) - ref_xyz.mean(0) @ R.T, rms


def rotate_monomer(ref: Monomer, target_atoms, tol: float = 1e-6) -> Monomer:
    """Place the orbitals of a reference monomer on a rigidly moved copy of it.

    The target atoms must be the reference atoms (same order) after a rotation and a
    translation. p functions rotate with R, s functions are unchanged, so only s/p basis
    sets (e.g. 6-31G, STO-3G) are supported. TDA amplitudes are unchanged. This is how
    the paper gives every site the orbitals of one reference calculation per species,
    which fixes the gauge of all LE-CT couplings across independent runs.
    """
    from pyscf import gto
    R, _, rms = kabsch(ref.xyz, np.array([a[1] for a in target_atoms], float))
    if rms > tol:
        raise ValueError(f"target is not a rigid copy of the reference (rms {rms:.2e} A)")
    mol = gto.M(atom=ref.atoms, basis=ref.basis, unit="Angstrom", verbose=0)
    T = np.eye(mol.nao)
    for ib in range(mol.nbas):
        l = mol.bas_angular(ib)
        if l == 0:
            continue
        if l > 1:
            raise ValueError("rotation implemented for s/p basis sets only")
        p0 = mol.ao_loc[ib]
        for c in range(mol.bas_nctr(ib)):
            sl = slice(p0 + 3 * c, p0 + 3 * c + 3)
            T[sl, sl] = R
    C = np.asarray(ref.C, float)
    S0 = mol.intor("int1e_ovlp")
    w, U = np.linalg.eigh(C.T @ S0 @ C)
    C = C @ (U * w ** -0.5) @ U.T
    X = np.asarray(ref.X, float)
    X = X / np.linalg.norm(X.reshape(len(X), -1), axis=1)[:, None, None]
    return Monomer(atoms=list(target_atoms), basis=ref.basis, C=T @ C, occ=ref.occ.copy(), e=ref.e.copy(), X=X)
