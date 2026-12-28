"""Multi-channel projection diabatization: 4 LE references + CT configurations over several orbital channels.
CT A->B channels: hole in A's {HOMO, HOMO-1, ...}, electron in B's {LUMO, LUMO+1, ...}; same for B->A."""
import json, numpy as np
from pyscf import gto
H2MEV = 27211.386245988


def diabatize_mc(dim, A, B, basis, n_le=2, n_occ=2, n_vir=2, n_ct_per_dir=1, cap_min_ct=0.3):
    atoms = json.loads(str(dim["atoms"]))
    mol = gto.M(atom=[(s, tuple(x)) for s, x in atoms], basis=basis, verbose=0)
    S = mol.intor("int1e_ovlp"); nA = A["C"].shape[0]
    CA = np.zeros((mol.nao, A["C"].shape[1])); CA[:nA] = A["C"]
    CB = np.zeros((mol.nao, B["C"].shape[1])); CB[nA:] = B["C"]
    occ = dim["occ"].astype(bool); Co, Cv = dim["C"][:, occ], dim["C"][:, ~occ]
    oA, oB = A["occ"].astype(bool), B["occ"].astype(bool)
    OoA, OvA = Co.T @ S @ CA[:, oA], Cv.T @ S @ CA[:, ~oA]
    OoB, OvB = Co.T @ S @ CB[:, oB], Cv.T @ S @ CB[:, ~oB]
    hA, hB = oA.sum() - 1, oB.sum() - 1
    refs, labels = [], []
    for k in range(n_le): refs.append(OoA @ A["X"][k].astype(float) @ OvA.T); labels.append(f"LE_A{k+1}")
    for k in range(n_le): refs.append(OoB @ B["X"][k].astype(float) @ OvB.T); labels.append(f"LE_B{k+1}")
    for (Oo, Ov, h, tag) in ((OoA, OvB, hA, "AB"), (OoB, OvA, hB, "BA")):
        for i in range(n_occ):
            for a in range(n_vir):
                refs.append(np.outer(Oo[:, h - i], Ov[:, a])); labels.append(f"CT_{tag}_H-{i}_L+{a}")
    R = np.array([r.ravel() / np.linalg.norm(r) for r in refs])
    X = dim["X"].astype(float); P = R @ X.reshape(len(X), -1).T
    cap_each = (P ** 2).sum(1)
    E = dim["E"]
    # CT configurations of one direction span a subspace; its captured weight is what matters
    ctAB = [q for q, l in enumerate(labels) if l.startswith("CT_AB")]; ctBA = [q for q, l in enumerate(labels) if l.startswith("CT_BA")]
    def sub_cap(idx):
        Rs = R[idx]; Q, _ = np.linalg.qr(Rs.T)                     # orthonormal basis of the reference subspace
        Ps = Q.T @ X.reshape(len(X), -1).T
        w = np.linalg.eigvalsh(Ps @ Ps.T)                          # captured weight of each direction inside it
        return w
    # one optimized CT reference per direction (more if asked): the channel mixture with the largest captured weight
    Xf = X.reshape(len(X), -1).T
    newrefs = [R[q] for q in range(2 * n_le)]; newlab = labels[:2 * n_le]; ctinfo = {}
    for tag, idx in (("AB", ctAB), ("BA", ctBA)):
        Q, _ = np.linalg.qr(R[idx].T); Ps = Q.T @ Xf
        w, U = np.linalg.eigh(Ps @ Ps.T); o = np.argsort(-w)
        for r_ in range(n_ct_per_dir):
            u = U[:, o[r_]]; ref = Q @ u
            newrefs.append(ref); newlab.append(f"CT_{tag}_{r_+1}")
            ctinfo[f"CT_{tag}_{r_+1}"] = dict(cap=float(w[o[r_]]), channel_weights=(R[idx] @ ref) ** 2)
    Rn = np.array(newrefs); Pn = Rn @ Xf; capn = (Pn ** 2).sum(1)
    keep = np.array([True] * (2 * n_le) + [capn[q] >= cap_min_ct for q in range(2 * n_le, len(Rn))])
    Pk = Pn[keep]; w, V = np.linalg.eigh(Pk @ Pk.T)
    if w.min() < 1e-8: raise ValueError("dependent references")
    Dk = V @ np.diag(w ** -0.5) @ V.T @ Pk
    Hk = Dk @ np.diag(E) @ Dk.T * H2MEV
    return dict(H=0.5 * (Hk + Hk.T), labels=[l for l, k in zip(newlab, keep) if k], cap=capn[keep], ctinfo=ctinfo,
                cap_single=cap_each, D=Dk, overlap=Rn[keep] @ Rn[keep].T)


def spectrum_check(H, E_meV):
    """Largest distance from a block eigenvalue to the nearest pair TDDFT state (meV)."""
    ev = np.linalg.eigvalsh(H); E = np.sort(np.asarray(E_meV))
    return float(max(np.min(np.abs(E - e)) for e in ev)), ev


def effective_block(dim, A, B, basis, lam_ref_meV, n_occ=3, n_vir=3, n_le_all=4, ct_min=0.3):
    """Exact-as-possible pair block on [A S1, A S2, B S1, B S2, CT A->B, CT B->A].
    All monomer states (n_le_all per molecule) and one channel-optimized CT per direction are diabatized together,
    then the higher LE states (S3, S4) are folded in by Loewdin partitioning at lam_ref:
        H_eff = H_PP - H_PQ (H_QQ - lam_ref)^-1 H_QP.
    Returns the 6x6 block, captured weights, the partitioning gap and the bound on |H_eff(lam) - H_eff(lam_ref)|."""
    r = diabatize_mc(dim, A, B, basis, n_le_all, n_occ, n_vir, 1, ct_min)
    lab = r["labels"]; H = r["H"]
    want = ("LE_A1", "LE_A2", "LE_B1", "LE_B2", "CT_AB_1", "CT_BA_1")
    P = [lab.index(x) for x in want if x in lab]
    Q = [q for q in range(len(lab)) if q not in P]
    Hpp, Hpq, Hqq = H[np.ix_(P, P)], H[np.ix_(P, Q)], H[np.ix_(Q, Q)]
    qmin = np.linalg.eigvalsh(Hqq).min()
    G = np.linalg.inv(Hqq - lam_ref_meV * np.eye(len(Q)))
    Heff = Hpp - Hpq @ G @ Hpq.T
    nV = np.linalg.norm(Hpq, 2)
    def slope_bound(lam):   # |Sigma(lam) - Sigma(lam_ref)| <= ||V||^2 |lam-lam_ref| / ((q-lam)(q-lam_ref))
        return nV ** 2 * abs(lam - lam_ref_meV) / ((qmin - lam) * (qmin - lam_ref_meV))
    cap = dict(zip(lab, r["cap"]))
    H6 = np.full((6, 6), np.nan); idx = [want.index(lab[q]) for q in P]
    H6[np.ix_(idx, idx)] = 0.5 * (Heff + Heff.T)
    return dict(H=H6, cap=[cap.get(x, 0.0) for x in want], q_min=float(qmin), coupling_norm=float(nV),
                slope_bound=slope_bound, full=H, labels=lab, ctinfo=r["ctinfo"])
