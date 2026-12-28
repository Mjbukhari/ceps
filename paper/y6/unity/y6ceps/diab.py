"""Projection diabatization of a pair's TDA states onto [A S1, A S2, B S1, B S2, CT A->B, CT B->A] (Loewdin)."""
import json, numpy as np
from pyscf import gto
H2MEV = 27211.386245988


def load(p):
    z = np.load(p, allow_pickle=False); return {k: z[k] for k in z.files}


def diabatize(dim, A, B, basis, n_le=2, cap_min_le=0.8, cap_min_ct=0.7):
    atoms = json.loads(str(dim["atoms"]))
    mol = gto.M(atom=[(s, tuple(x)) for s, x in atoms], basis=basis, verbose=0)
    S = mol.intor("int1e_ovlp"); nA = A["C"].shape[0]
    CA = np.zeros((mol.nao, A["C"].shape[1])); CA[:nA] = A["C"]
    CB = np.zeros((mol.nao, B["C"].shape[1])); CB[nA:] = B["C"]
    occ = dim["occ"].astype(bool); Co, Cv = dim["C"][:, occ], dim["C"][:, ~occ]
    oA, oB = A["occ"].astype(bool), B["occ"].astype(bool)
    OoA, OvA = Co.T @ S @ CA[:, oA], Cv.T @ S @ CA[:, ~oA]
    OoB, OvB = Co.T @ S @ CB[:, oB], Cv.T @ S @ CB[:, ~oB]
    refs = [OoA @ A["X"][k].astype(float) @ OvA.T for k in range(n_le)]
    refs += [OoB @ B["X"][k].astype(float) @ OvB.T for k in range(n_le)]
    refs.append(np.outer(OoA[:, oA.sum() - 1], OvB[:, 0])); refs.append(np.outer(OoB[:, oB.sum() - 1], OvA[:, 0]))
    R = np.array([r.ravel() / np.linalg.norm(r) for r in refs])
    X = dim["X"].astype(float); P = R @ X.reshape(len(X), -1).T          # overlaps <ref|adiabatic state>
    cap = (P ** 2).sum(1)                                                    # captured weight of each reference
    keep = np.array([cap[q] >= (cap_min_le if q < 2 * n_le else cap_min_ct) for q in range(len(cap))])
    Pk = P[keep]; w, V = np.linalg.eigh(Pk @ Pk.T)
    Dk = V @ np.diag(w ** -0.5) @ V.T @ Pk                                   # Loewdin-orthogonalized diabats (kept references)
    Hk = Dk @ np.diag(dim["E"]) @ Dk.T
    H = np.full((len(cap), len(cap)), np.nan); H[np.ix_(keep, keep)] = 0.5 * (Hk + Hk.T) * H2MEV
    Dm = np.zeros((len(cap), P.shape[1])); Dm[keep] = Dk
    ref_overlap = R @ R.T                                                    # non-orthogonality of the references
    return H, cap, Dm, ref_overlap


def le_sign(mono, ref_dip):
    """Sign of each monomer state relative to the model gauge, from the transition dipole (a.u.) vs the model's."""
    s, c = [], []
    for k in range(2):
        d = np.asarray(mono["transition_dipole"][k]); r = np.asarray(ref_dip[k])
        cos = float(d @ r / (np.linalg.norm(d) * np.linalg.norm(r) + 1e-30))
        s.append(1 if cos >= 0 else -1); c.append(cos)
    return s, c
