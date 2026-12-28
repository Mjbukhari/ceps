"""Combine saved monomer + dimer results into diabatic pair blocks."""
import json, numpy as np
from pyscf import gto
HARTREE_TO_MEV = 27211.386245988
def load(p):
    z = np.load(p, allow_pickle=False); return {k: z[k] for k in z.files}
def diabatize(dim, A, B, n_le):
    cfg = json.loads(str(dim["cfg"]))
    mol = gto.M(atom=[(s, tuple(x)) for s, x in json.loads(str(dim["atoms"]))], basis=cfg["basis"], verbose=0)
    S = mol.intor("int1e_ovlp"); nA = A["C"].shape[0]
    CA = np.zeros((mol.nao, A["C"].shape[1])); CA[:nA] = A["C"]
    CB = np.zeros((mol.nao, B["C"].shape[1])); CB[nA:] = B["C"]
    occ = dim["occ"]; Co, Cv = dim["C"][:, occ], dim["C"][:, ~occ]
    oA, oB = A["occ"], B["occ"]
    OoA, OvA = Co.T @ S @ CA[:, oA], Cv.T @ S @ CA[:, ~oA]
    OoB, OvB = Co.T @ S @ CB[:, oB], Cv.T @ S @ CB[:, ~oB]
    refs = [OoA @ A["X"][k].astype(float) @ OvA.T for k in range(n_le)]
    refs += [OoB @ B["X"][k].astype(float) @ OvB.T for k in range(n_le)]
    refs.append(np.outer(OoA[:, oA.sum() - 1], OvB[:, 0])); refs.append(np.outer(OoB[:, oB.sum() - 1], OvA[:, 0]))
    R = np.array([r.ravel() / np.linalg.norm(r) for r in refs])
    X = dim["X"].astype(float); P = R @ X.reshape(len(X), -1).T
    cap = (P ** 2).sum(1); w, V = np.linalg.eigh(P @ P.T)
    D = V @ np.diag(w ** -0.5) @ V.T @ P
    H = D @ np.diag(dim["E"]) @ D.T
    return 0.5 * (H + H.T) * HARTREE_TO_MEV, cap
