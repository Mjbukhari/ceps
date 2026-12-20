"""Physical pair descriptors, computed in seconds from monomer reference orbitals.

For a pair (A, B) with monomer orbitals placed on the actual geometry:

* ``S_hh, S_ll, S_hl, S_lh``: intermolecular HOMO/LUMO overlaps;
* ``Jc``: transition-charge Coulomb coupling of the lowest LE states (Mulliken charges);
* ``Vhe_AB, Vhe_BA``: hole-electron Coulomb energy of each CT direction;
* ``Vq_AB, Vq_BA``: charge-quadrupole energy (Eq. 7 of the paper);
* ``shift_A, shift_B``: electrostatic shift of each local exciton in the partner's field;
* ``disp``: dispersion sum over all atom pairs, sum r^-6 (r in Angstrom);
* ``e_A[s], h_A[s], e_B[s], h_B[s]``: overlaps weighted by the TDA amplitudes of LE state
  s, for electron and hole transfer (reduce to S_ll, S_hh for pure HOMO->LUMO);
* ``d_com, d_atom``: centre and nearest-atom distances (Angstrom), for baselines.

Energies in meV. Requires PySCF for the AO overlap integrals.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from .constants import BOHR_TO_ANGSTROM, HARTREE_TO_MEV
from .monomer import Monomer


def monomer_properties(mono: Monomer) -> Dict:
    """Mulliken populations of HOMO, LUMO, ground state, transition and exciton density."""
    from pyscf import gto
    mol = gto.M(atom=mono.atoms, basis=mono.basis, unit="Angstrom", verbose=0)
    S = mol.intor("int1e_ovlp")
    C, occ, h = mono.C, np.asarray(mono.occ, bool), mono.homo
    lab = np.array([a[0] for a in mol.ao_labels(fmt=False)])

    def mull(Pm):
        dd = np.diag(Pm @ S)
        return np.array([dd[lab == a].sum() for a in range(mol.natm)])

    ch, cl = C[:, h], C[:, h + 1]
    X = mono.X
    Co = C[:, occ]
    Cv = C[:, ~occ][:, :X.shape[2]]
    T = np.sqrt(2) * Co @ X[0] @ Cv.T
    qts, ratios = [], []
    dip = mol.intor("int1e_r")
    xyz_bohr = mol.atom_coords()
    for s_ in range(X.shape[0]):
        Ts = np.sqrt(2) * Co @ X[s_] @ Cv.T
        q = mull(0.5 * (Ts + Ts.T))
        mu_exact = -np.einsum("xij,ij->x", dip, Ts)
        mu_q = -(q[:, None] * xyz_bohr).sum(0)
        qts.append(q)
        ratios.append(float(np.dot(mu_exact, mu_exact) / max(np.dot(mu_q, mu_q), 1e-30)))
    return dict(qts=qts, dipole_ratio=ratios,
        qh=mull(np.outer(ch, ch)), ql=mull(np.outer(cl, cl)),
        q0=mol.atom_charges() - mull(2 * Co @ Co.T),
        qt=mull(0.5 * (T + T.T)),
        dq=mull(Cv @ (X[0].T @ X[0]) @ Cv.T - Co @ (X[0] @ X[0].T) @ Co.T),
        xyz=mol.atom_coords() * BOHR_TO_ANGSTROM, Co=Co, Cv=Cv, nao=mol.nao,
    )


def _coul(qa, xa, qb, xb) -> float:
    r = np.linalg.norm(xa[:, None] - xb[None], axis=-1) / BOHR_TO_ANGSTROM
    return float(qa @ (1 / r) @ qb) * HARTREE_TO_MEV


def transition_charge_couplings(propsA: Dict, propsB: Dict) -> np.ndarray:
    """Coulomb couplings of the Mulliken transition charges of every LE pair (meV)."""
    return np.array([[_coul(qa, propsA["xyz"], qb, propsB["xyz"]) for qb in propsB["qts"]] for qa in propsA["qts"]])


def pair_descriptors(monoA: Monomer, monoB: Monomer, propsA: Dict = None, propsB: Dict = None,
                     species=("A", "B")) -> Dict:
    """Descriptors of the pair (A, B). Pass precomputed ``monomer_properties`` to save time."""
    from pyscf import gto
    A = propsA or monomer_properties(monoA)
    B = propsB or monomer_properties(monoB)
    mol = gto.M(atom=monoA.atoms + monoB.atoms, basis=monoA.basis, unit="Angstrom", verbose=0)
    S = mol.intor("int1e_ovlp")[:A["nao"], A["nao"]:]
    hA, hB = monoA.homo, monoB.homo
    ha, la = monoA.C[:, hA], monoA.C[:, hA + 1]
    hb, lb = monoB.C[:, hB], monoB.C[:, hB + 1]
    r = np.linalg.norm(A["xyz"][:, None] - B["xyz"][None], axis=-1)
    f = dict(
        S_hh=float(ha @ S @ hb), S_ll=float(la @ S @ lb), S_hl=float(ha @ S @ lb), S_lh=float(la @ S @ hb),
        Jc=_coul(A["qt"], A["xyz"], B["qt"], B["xyz"]),
        Vhe_AB=-_coul(A["qh"], A["xyz"], B["ql"], B["xyz"]),
        Vhe_BA=-_coul(B["qh"], B["xyz"], A["ql"], A["xyz"]),
        Vq_AB=_coul(A["qh"], A["xyz"], B["q0"], B["xyz"]) - _coul(A["q0"], A["xyz"], B["ql"], B["xyz"]),
        Vq_BA=_coul(B["qh"], B["xyz"], A["q0"], A["xyz"]) - _coul(B["q0"], B["xyz"], A["ql"], A["xyz"]),
        shift_A=_coul(A["dq"], A["xyz"], B["q0"], B["xyz"]),
        shift_B=_coul(B["dq"], B["xyz"], A["q0"], A["xyz"]),
        disp=float((r ** -6).sum()),
        species_A=str(species[0]), species_B=str(species[1]),
        d_com=float(np.linalg.norm(monoA.xyz.mean(0) - monoB.xyz.mean(0))),
        d_atom=float(r.min()),
    )

    def weighted(MX, PX, MY, PY, Sxy):
        LY = PY["Cv"][:, 0]
        HY = PY["Co"][:, -1]
        hx = PX["Co"].shape[1] - 1
        e, h = [], []
        for s in range(MX.n_le):
            Xs = MX.X[s]
            e.append(float(Xs[hx, :] @ (PX["Cv"].T @ Sxy @ LY)))
            h.append(float(Xs[:, 0] @ (PX["Co"].T @ Sxy @ HY)))
        return e, h

    f["e_A"], f["h_A"] = weighted(monoA, A, monoB, B, S)
    f["e_B"], f["h_B"] = weighted(monoB, B, monoA, A, S.T)
    return f
