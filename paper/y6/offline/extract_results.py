"""Run on Unity from the y6-unity folder:  source env.sh && python extract_results.py
Re-diabatizes every measured film pair with multi-channel CT references (S3/S4 folded in) and saves the small numbers
needed for the certificate, plus each film molecule's charges, into y6_results_extract.zip (well under 25 MB)."""
import os, sys, glob, json, zipfile, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results")
from y6ceps.model import certify_v8 as C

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


def load(p):
    z = np.load(p, allow_pickle=False); return {k: z[k] for k in z.files}

D4 = np.load(os.path.join(HERE, "y6ceps", "model", "film4_feats.npz"), allow_pickle=True); PAIRS = D4["pairs"]; CW = D4["Cw"]
def model_dip(m):
    XA = np.array([x for _, x in C.PL.place(CW[m])[0]]); return [C.DQ[k] @ XA for k in (0, 1)]
LAM_REF, WIN, CT_MIN = 1600.0, (1350.0, 1900.0), 0.3
pairs_out, mono_out, fails = {}, {}, []
for f in sorted(glob.glob(os.path.join(RES, "raw", "mono", "fmol_*.npz"))):
    m = int(os.path.basename(f)[5:10]); d = load(f); occ = d["occ"].astype(bool); h = int(occ.sum()) - 1
    td = d["transition_dipole"]; md = model_dip(m)
    mono_out[m] = dict(E_meV=(d["E"] * H2MEV).tolist(), f=d["f"].tolist(), transition_dipole=td.tolist(),
                       sign=[1 if np.dot(td[k], md[k]) >= 0 else -1 for k in (0, 1)],
                       dipole_cos=[float(np.dot(td[k], md[k]) / (np.linalg.norm(td[k]) * np.linalg.norm(md[k]) + 1e-30)) for k in (0, 1)],
                       mo_energy_meV=(d["mo_energy"][h - 5:h + 7] * H2MEV).tolist(),
                       lowdin_charges=d["lowdin_charges"].astype(np.float32).tolist(),
                       transition_charges=d["transition_charges_lowdin"].astype(np.float32).tolist(),
                       excitation_charge_change=d["excitation_charge_change_lowdin"].astype(np.float32).tolist(),
                       frontier_lowdin_pop=d["frontier_lowdin_pop"].astype(np.float32).tolist())
for f in sorted(glob.glob(os.path.join(RES, "raw", "dimer", "fpair_*.npz"))):
    n = int(os.path.basename(f)[6:11]); i, j = int(PAIRS[n, 0]), int(PAIRS[n, 1])
    fa, fb = os.path.join(RES, "raw", "mono", f"fmol_{i:05d}.npz"), os.path.join(RES, "raw", "mono", f"fmol_{j:05d}.npz")
    if not (os.path.exists(fa) and os.path.exists(fb)): continue
    try:
        Dm, A, B = load(f), load(fa), load(fb)
        r = effective_block(Dm, A, B, "6-31g", LAM_REF, ct_min=CT_MIN)
        Ed = np.sort(Dm["E"] * H2MEV); H = r["H"]; keep = ~np.isnan(np.diag(H))
        ev = np.linalg.eigvalsh(H[np.ix_(keep, keep)]); spec = float(max(np.min(np.abs(Ed - x)) for x in ev[:3]))
        slope = max(r["slope_bound"](WIN[0]), r["slope_bound"](WIN[1]))
        sg = np.array(mono_out[i]["sign"] + mono_out[j]["sign"] + [1, 1], float); Hf = H * np.outer(sg, sg)
        pairs_out[n] = dict(H=np.where(np.isnan(Hf), None, Hf).tolist(), cap=[float(c) for c in r["cap"]],
                            ct_present=[bool(keep[4]), bool(keep[5])], eps=spec + slope + 0.5, spectrum_err_meV=spec,
                            slope_bound_meV=float(slope), q_min_meV=r["q_min"], E_dimer_meV=Ed.tolist(), f_dimer=Dm["f"].tolist(),
                            ct_capture={k: v["cap"] for k, v in r["ctinfo"].items()},
                            ct_channel_weights={k: np.asarray(v["channel_weights"]).round(4).tolist() for k, v in r["ctinfo"].items()},
                            full_block=r["full"].round(3).tolist(), full_labels=r["labels"], mol_a=i, mol_b=j)
        print(f"pair {n}: CT capture {[round(v['cap'], 2) for v in r['ctinfo'].values()]}, spectrum error {spec:.1f} meV", flush=True)
    except Exception as ex:
        fails.append([n, str(ex)]); print(f"pair {n}: FAILED {ex}", flush=True)
out = os.path.join(HERE, "y6_results_extract.zip")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("film_pair_blocks_mc.json", json.dumps({str(k): v for k, v in pairs_out.items()}))
    z.writestr("film_monomers_full.json", json.dumps({str(k): v for k, v in mono_out.items()}))
    z.writestr("failures.json", json.dumps(fails))
print(f"done: {len(pairs_out)} pairs, {len(mono_out)} molecules, {len(fails)} failures -> {out} ({os.path.getsize(out)/1e6:.1f} MB)")
