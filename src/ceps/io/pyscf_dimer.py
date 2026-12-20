"""PySCF reader: dimer TDA-DFT -> diabatic pair block by projection diabatization.

This is the procedure of the paper (Computational details, "TDDFT pair blocks"):

1. monomer TDA (``n_le`` states) gives monomer orbitals and amplitudes;
2. dimer TDA gives ``2 n_le + 2 + n_extra`` adiabatic states;
3. the dimer states are projected onto the LE references (monomer TDA states embedded in
   the dimer orbital space) and the two CT references HOMO_A -> LUMO_B and
   HOMO_B -> LUMO_A, the projections are Loewdin-orthogonalized, and the adiabatic
   energies are rotated into this diabatic basis.

The captured weight of every diabatic state in the adiabatic space is returned; the paper
requires at least 0.95.

For consistent signs across independent pair calculations, compute one reference monomer
per species with :func:`monomer_tda` (``canonical=True``) and place it on every site with
:func:`ceps.monomer.rotate_monomer`.

Requires PySCF (``pip install ceps[pyscf]``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..constants import HARTREE_TO_MEV
from ..hamiltonian import block_labels
from ..monomer import Monomer, canonical_signs


def run_tda(atoms, basis="6-31g", xc="wb97x", nstates=4, density_fit=True, grid_level=1,
            conv_tol=1e-8, td_conv_tol=1e-6, max_memory=4000, verbose=0):
    """Restricted Kohn-Sham (or HF for ``xc='hf'``) plus TDA. Returns (mol, mf, e_Ha, X)."""
    from pyscf import gto, dft, scf, tdscf
    mol = gto.M(atom=atoms, basis=basis, unit="Angstrom", verbose=verbose, max_memory=max_memory)
    if xc.lower() == "hf":
        mf = scf.RHF(mol)
    else:
        mf = dft.RKS(mol)
        mf.xc = xc
        mf.grids.level = grid_level
    if density_fit:
        mf = mf.density_fit()
    mf.conv_tol = conv_tol
    mf.kernel()
    td = tdscf.TDA(mf)
    td.nstates = nstates
    td.conv_tol = td_conv_tol
    td.kernel()
    X = np.array([xy[0] for xy in td.xy])
    X /= np.linalg.norm(X.reshape(len(X), -1), axis=1)[:, None, None]
    return mol, mf, np.asarray(td.e), X


def monomer_tda(atoms, basis="6-31g", xc="wb97x", n_le=2, canonical=True, extra_roots=2, **kw) -> Monomer:
    """Monomer TDA with ``n_le`` states. Two extra Davidson roots are requested, because with
    exactly ``n_le`` roots Davidson can miss the second-lowest state (seen for tetracene)."""
    mol, mf, e, X = run_tda(atoms, basis, xc, n_le + extra_roots, **kw)
    e, X = e[:n_le], X[:n_le]
    C = mf.mo_coeff
    if canonical:
        C, X = canonical_signs(C, X)
    return Monomer(atoms=list(atoms), basis=basis, C=np.asarray(C), occ=mf.mo_occ > 0, e=np.asarray(e), X=X)


@dataclass
class PairBlockResult:
    """Diabatic pair block of one dimer calculation."""

    H: np.ndarray            # (d, d) pair block in meV, basis of ceps.hamiltonian.block_labels
    labels: list
    captured: np.ndarray     # weight of each diabatic state in the adiabatic space
    E_adiabatic: np.ndarray  # dimer TDA energies (meV)
    ref_overlap: np.ndarray

    @property
    def H_hartree(self) -> np.ndarray:
        return self.H / HARTREE_TO_MEV


def diabatize(mol, mf, E, X, monoA: Monomer, monoB: Monomer, n_le: Optional[int] = None) -> PairBlockResult:
    """Projection diabatization of a finished dimer TDA calculation.

    ``mol`` must list the atoms of A first, then B, with the basis used for the monomers.
    """
    n_le = monoA.n_le if n_le is None else n_le
    S = mol.intor("int1e_ovlp")
    nA, nB = monoA.nao, monoB.nao
    if nA + nB != mol.nao:
        raise ValueError("dimer basis must be the union of the two monomer bases (A first)")

    def emb(Cm, first):
        out = np.zeros((nA + nB, Cm.shape[1]))
        if first:
            out[:nA] = Cm
        else:
            out[nA:] = Cm
        return out

    CA, CB = emb(monoA.C, True), emb(monoB.C, False)
    occD = mf.mo_occ > 0
    Co, Cv = mf.mo_coeff[:, occD], mf.mo_coeff[:, ~occD]
    oA, vA = monoA.occ, ~monoA.occ
    oB, vB = monoB.occ, ~monoB.occ
    OoA, OvA = Co.T @ S @ CA[:, oA], Cv.T @ S @ CA[:, vA]
    OoB, OvB = Co.T @ S @ CB[:, oB], Cv.T @ S @ CB[:, vB]
    refs = []
    for k in range(n_le):
        refs.append(OoA @ monoA.X[k] @ OvA.T)
    for k in range(n_le):
        refs.append(OoB @ monoB.X[k] @ OvB.T)
    hA, hB = monoA.homo, monoB.homo
    refs.append(np.outer(OoA[:, hA], OvB[:, 0]))
    refs.append(np.outer(OoB[:, hB], OvA[:, 0]))
    R = np.array([r.ravel() / np.linalg.norm(r) for r in refs])
    P = R @ X.reshape(len(X), -1).T
    captured = (P ** 2).sum(1)
    w, V = np.linalg.eigh(P @ P.T)
    if w.min() < 1e-10:
        lab = block_labels(n_le)
        raise ValueError("the dimer states do not span the diabatic references (captured weights "
                         + ", ".join(f"{l} {c:.3f}" for l, c in zip(lab, captured))
                         + "); compute more dimer states (n_extra)")
    D = V @ np.diag(w ** -0.5) @ V.T @ P
    H = D @ np.diag(E) @ D.T
    H = 0.5 * (H + H.T)
    return PairBlockResult(H=H * HARTREE_TO_MEV, labels=block_labels(n_le), captured=captured,
                           E_adiabatic=np.asarray(E) * HARTREE_TO_MEV, ref_overlap=R @ R.T)


def pair_block(monoA: Monomer, monoB: Monomer, xc="wb97x", n_extra=2, **kw) -> PairBlockResult:
    """Dimer TDA on the atoms of ``monoA`` + ``monoB`` and projection diabatization.

    ``2 n_le + 2 + n_extra`` dimer states are computed (8 for the paper's n_le = 2).
    """
    if monoA.basis != monoB.basis:
        raise ValueError("monomers must use the same basis")
    n_le = monoA.n_le
    nst = 2 * n_le + 2 + n_extra
    mol, mf, E, X = run_tda(monoA.atoms + monoB.atoms, monoA.basis, xc, nst, **kw)
    return diabatize(mol, mf, E, X, monoA, monoB, n_le)


def read_pair_npz(path: str) -> np.ndarray:
    """Pair block (meV) from a ``pair_iiii_jjjj.npz`` file written by the paper's pair code
    (which stores the block in Hartree under ``H``)."""
    return np.asarray(np.load(path)["H"], float) * HARTREE_TO_MEV
