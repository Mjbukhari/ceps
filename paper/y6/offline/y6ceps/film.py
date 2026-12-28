"""Film Hamiltonian of the Y6 film with measured (TDDFT) monomers and pair blocks inserted, and its certificate.

Model elements come from the CEPS element models (model/certify_v8.py). A molecule with its own monomer TDDFT gets its
measured S1/S2 energies. A pair with its own dimer TDDFT (and both monomers) gets its diabatized 6x6 block
[A S1, A S2, B S1, B S2, CT A->B, CT B->A] in place of every model element of that pair. Each element carries an
error bar; measured elements carry the TDDFT-level bars in settings.EPS_MEAS.
"""
import numpy as np, json
from scipy.special import erf
from scipy.spatial.distance import cdist
import scipy.sparse as sp, scipy.sparse.linalg as spl
from .model import certify_v8 as C

H2MEV = C.H2MEV


def model_site_base(tw):
    """Model S1/S2 site energy (meV) of every film molecule before the film calibration offset."""
    dg = np.array([C.twist_gap(t[0]) + C.twist_gap(t[1]) for t in tw])
    return np.array([[C.E_REF[k] + C.KAPPA[k] * dg[n] for k in (0, 1)] for n in range(len(tw))]), dg


def site_calibration(mono, base, default_off, default_eps, min_n=5):
    """Offset and held-out max bar of (TDDFT - model) site energies over the measured film molecules."""
    ms = sorted(mono)
    if len(ms) < min_n:
        return list(default_off), list(default_eps), dict(n=len(ms), note="too few measured molecules, default calibration")
    d = np.array([[mono[m]["E"][k] - base[m, k] for k in (0, 1)] for m in ms])
    off, eps, info = [], [], dict(n=len(ms), molecules=ms)
    for k in (0, 1):
        x = d[:, k]; ho = np.array([x[i] - np.mean(np.delete(x, i)) for i in range(len(x))])
        off.append(float(x.mean())); eps.append(float(np.abs(ho).max()))
        info[f"S{k+1}"] = dict(offset=float(x.mean()), sd=float(x.std()), heldout_rms=float(np.sqrt((ho ** 2).mean())),
                               heldout_max=float(np.abs(ho).max()))
    return off, eps, info


def build(film, mono, blocks, S, bar_floor=None, pair_class=None, site_override=None, ct_override=None):
    """film: dict(F, keys, pairs, Cw, imgs, tw). mono: {mol: dict(E=(S1,S2) meV, sign=(s1,s2))}.
    blocks: {pair index: dict(H=6x6 meV in the film gauge, cap=6 captured weights)}. S: settings module."""
    F, keys, P, Cw, imgs, tw = film["F"], list(film["keys"]), film["pairs"], film["Cw"], film["imgs"], film["tw"]
    kk = {x: i for i, x in enumerate(keys)}
    ns, npair = len(Cw), len(P); nle = 2 * ns; dim = nle + 2 * npair
    base, dg = model_site_base(tw)
    off, seps, calib = site_calibration(mono, base, C.SITE_OFF, C.SITE_EPS, S.SITE_CAL_MIN_MOLECULES)
    XA = {s: np.array([x for _, x in C.PL.place(Cw[s])[0]]) for s in range(ns)}
    M = S.EPS_MEAS
    rows, cols, vals = [], [], []
    er, ec, ev, ecl, ep, eval_, emeas = [], [], [], [], [], [], []

    bs = bar_floor or {}
    measured_bar = set(M.values())

    def put(r, c, v, e, cl, n, measured=False):
        if not measured:
            key = (cl, int(pair_class[n])) if (pair_class is not None and n >= 0) else cl
            e = max(e, bs.get(key, bs.get(cl, 0.0)) if isinstance(bs, dict) else 0.0)
        rows.append(r); cols.append(c); vals.append(v)
        if r != c: rows.append(c); cols.append(r); vals.append(v)
        er.append(r); ec.append(c); ev.append(e); ecl.append(cl); ep.append(n); eval_.append(v); emeas.append(measured)

    measured_pairs = []
    for n in range(npair):
        M = S.EPS_MEAS
        i, j, im = int(P[n, 0]), int(P[n, 1]), int(P[n, 2]); a, b = i, j
        f = F[n]; xa = XA[i]; xb = XA[j] + imgs[im]; r = cdist(xa, xb) * C.A2B; Kb = 1 / r
        Ks = C.ALPHA / r + C.BETA * erf(C.OMEGA * r) / r
        cAB, cBA = nle + 2 * n, nle + 2 * n + 1
        blk = blocks.get(n)
        if blk is not None and i in mono and j in mono:
            measured_pairs.append(n)
            H, cap = np.asarray(blk["H"]), np.asarray(blk["cap"])
            if "eps" in blk:                                   # multi-channel effective block: one measured bar per pair
                le_ok = [True] * 4; ct_ok = list(blk["ct_present"]); pe = float(blk["eps"])
                M = {k: pe for k in S.EPS_MEAS}; M["site"] = S.EPS_MEAS["site"]; ctbar = [pe, pe]
            else:
                M = S.EPS_MEAS
                le_ok = [cap[q] >= S.CAP_MIN_LE for q in range(4)]
                ct_ok = [cap[4] >= S.CAP_MIN_CT, cap[5] >= S.CAP_MIN_CT]
                ctbar = [M["ct"] if cap[4 + q] >= S.CAP_GOOD_CT else M["ct_lowcap"] for q in (0, 1)]
        else:
            blk = None
        # site energy shifts from this neighbour (diagonal) and S1-S2 mixing on each molecule
        for side, (s_, X1, X2, KK, q0) in (("A", (a, xa, xb, Kb, 0)), ("B", (b, xb, xa, Kb.T, 2))):
            es = [-(C.DQ[t] @ KK @ C.Q0) * H2MEV for t in (0, 1)]
            mod = [es[0], C.SM["S2_const"] + C.SM["S2_slope"] * es[1]]
            for t in (0, 1):
                if blk is not None and le_ok[q0 + t]:
                    put(2 * s_ + t, 2 * s_ + t, H[q0 + t, q0 + t] - mono[s_]["E"][t], M["shift"], "neighbour shift", n, True)
                else:
                    put(2 * s_ + t, 2 * s_ + t, mod[t], (19.0 + 0.75 * abs(es[0])) if t == 0 else 59.8, "neighbour shift", n)
            if blk is not None and le_ok[q0] and le_ok[q0 + 1]:
                put(2 * s_, 2 * s_ + 1, H[q0, q0 + 1], M["intra"], "S1-S2 mixing", n, True)
            else:
                put(2 * s_, 2 * s_ + 1, C.EM["intra"]["w"][0], C.EM["intra"]["eps"], "S1-S2 mixing", n)
        # LE-LE couplings
        for ka in (0, 1):
            for kb in (0, 1):
                if blk is not None and le_ok[ka] and le_ok[2 + kb]:
                    put(2 * a + ka, 2 * b + kb, H[ka, 2 + kb], M["J"], "coupling J", n, True)
                else:
                    cls = "J11" if ka == kb == 0 else "Jother"
                    put(2 * a + ka, 2 * b + kb, f[kk[f"J{ka}{kb}"]], C.EM[cls]["eps"], "coupling J", n)
        # CT energies (model as in certify_v8)
        envAB = (C.QH @ (Kb @ C.Q0)) * H2MEV - (C.QL @ (Kb.T @ C.Q0)) * H2MEV
        envBA = (C.QH @ (Kb.T @ C.Q0)) * H2MEV - (C.QL @ (Kb @ C.Q0)) * H2MEV
        vAB = C.VEH_SCALE * (C.QH @ Ks @ C.QL) * H2MEV; vBA = C.VEH_SCALE * (C.QH @ Ks.T @ C.QL) * H2MEV
        dLa, dLb = dg[a] * 1.03, dg[b] * 1.03
        eAB = (C.EL + dLb) - C.EH + envAB - vAB + C.CT_OFFSET + C.CT_RELAX + C.DCH[n, 0]
        eBA = (C.EL + dLa) - C.EH + envBA - vBA + C.CT_OFFSET + C.CT_RELAX + C.DCH[n, 1]
        epsAB = C.EPS_CT + C.EPS_GAP + 0.3 * abs(dLb); epsBA = C.EPS_CT + C.EPS_GAP + 0.3 * abs(dLa)
        if n in C.OWN:
            eAB = C.OWN[n][0] + dLb + C.OWN_OFFSET + C.CT_RELAX; eBA = C.OWN[n][1] + dLa + C.OWN_OFFSET + C.CT_RELAX
            epsAB = C.EPS_OWN + C.EPS_GAP + 0.3 * abs(dLb); epsBA = C.EPS_OWN + C.EPS_GAP + 0.3 * abs(dLa)
        ct_model = [(eAB, epsAB), (eBA, epsBA)]
        if ct_override is not None:
            ct_model = [(ct_override["E"][n, 0], ct_override["eps"][n, 0]), (ct_override["E"][n, 1], ct_override["eps"][n, 1])]
        mc_absent = [blk is not None and "eps" in blk and not ct_ok[q] for q in (0, 1)]
        for q, c_ in ((0, cAB), (1, cBA)):
            if mc_absent[q]:
                put(c_, c_, 1.0e6, 0.0, "CT energy", n, True); continue
            if blk is not None and ct_ok[q]:
                put(c_, c_, H[4 + q, 4 + q], ctbar[q], "CT energy", n, True)
            else:
                put(c_, c_, ct_model[q][0], ct_model[q][1], "CT energy", n)
        if any(mc_absent):
            pass
        elif blk is not None and all(ct_ok):
            put(cAB, cBA, H[4, 5], M["ctct"], "CT-CT", n, True)
        else:
            put(cAB, cBA, C.EM["CTCT"]["w"][0], C.EM["CTCT"]["eps"], "CT-CT", n)
        # LE-CT couplings: (row, CT column, model key, model class)
        for t in (0, 1):
            for (lr, lq, c_, cq, key, cls) in ((2 * a + t, t, cAB, 0, f"e_A{t}", f"LECT_e{t}"), (2 * a + t, t, cBA, 1, f"h_A{t}", f"LECT_h{t}"),
                                               (2 * b + t, 2 + t, cAB, 0, f"h_B{t}", f"LECT_h{t}"), (2 * b + t, 2 + t, cBA, 1, f"e_B{t}", f"LECT_e{t}")):
                if mc_absent[cq]:
                    continue
                if blk is not None and le_ok[lq] and ct_ok[cq]:
                    put(lr, c_, H[lq, 4 + cq], M["lect"], "LE-CT", n, True)
                else:
                    put(lr, c_, C.EM[cls]["w"][0] * f[kk[key]], C.EM[cls]["eps"], "LE-CT", n)
    # monomer site energies
    site_mol = []
    for s_ in range(ns):
        for t in (0, 1):
            if s_ in mono:
                put(2 * s_ + t, 2 * s_ + t, mono[s_]["E"][t], M["site"], "site energy", -1, True)
            elif site_override is not None:
                put(2 * s_ + t, 2 * s_ + t, site_override["E"][s_, t], site_override["eps"][s_, t], "site energy", -1, True)
            else:
                put(2 * s_ + t, 2 * s_ + t, base[s_, t] + off[t], seps[t], "site energy", -1, True)
            site_mol.append(s_)
    Hm = sp.csr_matrix((vals, (rows, cols)), shape=(dim, dim))
    er, ec, ev = np.array(er), np.array(ec), np.array(ev)
    Es = sp.coo_matrix((ev, (er, ec)), shape=(dim, dim)).tocsr(); Es = (Es + Es.T - sp.diags(Es.diagonal())).tocsr()
    return dict(bar_floor=dict(bs), H=Hm, Es=Es, er=er, ec=ec, ev=ev, val=np.array(eval_), meas=np.array(emeas), ecl=np.array(ecl), ep=np.array(ep), ns=ns, nle=nle, npair=npair, dim=dim,
                site_calibration=calib, site_offset=off, site_bar=seps, measured_pairs=measured_pairs,
                measured_mols=sorted(mono))


def lowest(Hm, k):
    w, V = spl.eigsh(Hm, k=k, sigma=float(Hm.diagonal().min()) - 300, which="LM")
    o = np.argsort(w); return w[o], V[:, o]


def certify(Hd, nstates):
    """Theorem 4 quantities for the lowest nstates model states. All energies in meV."""
    H, Es, er, ec, ev, nle = Hd["H"], Hd["Es"], Hd["er"], Hd["ec"], Hd["ev"], Hd["nle"]
    w, V = lowest(H, nstates + 1)
    fac = np.where(er == ec, 1.0, 2.0)
    X = np.abs(V)
    delta = np.array([np.sum(fac * ev * X[er, s] * X[ec, s]) for s in range(nstates + 1)])        # first-order term
    EX = Es @ X
    eta = np.linalg.norm(EX, axis=0)                                                              # ||eps |x|||
    cluster = float(np.linalg.norm(EX[:, :nstates], 2))                                           # Kahan cluster residual bound
    U = []                                                                                        # Rayleigh-Ritz / Cauchy upper bounds
    for k in range(1, nstates + 1):
        G = X[:, :k].T @ EX[:, :k]
        U.append(float(w[k - 1] + np.linalg.norm(G, 2)))
    d = Es.diagonal(); O = (Es - sp.diags(d)).tocsr()
    nO = float(spl.eigsh(O, k=1, which="LA")[0][0]) if O.nnz else 0.0                             # ||O||_2 (Perron root)
    wm = lowest((H - sp.diags(d)).tocsr(), nstates + 1)[0]
    L_split = wm - nO                                                                             # lambda_k(H - D) - ||O||
    states = []
    for s in range(nstates):
        lam, de, et = float(w[s]), float(delta[s]), float(eta[s])
        a = U[s - 1] if s > 0 else -np.inf                                                        # >= lambda_{k-1}(H)
        b = float(L_split[s + 1])                                                                 # <= lambda_{k+1}(H)
        kt = None
        if b > lam + de and a < lam - de:
            lo = lam - de - et ** 2 / (b - lam - de)
            hi = lam + de + (et ** 2 / (lam - de - a) if np.isfinite(a) else 0.0)
            hi = min(hi, U[s]); kt = (lo, hi)
        ctw = float((V[nle:, s] ** 2).sum())
        ct_low = None
        if kt is not None:
            g = min(lam - de - a if np.isfinite(a) else np.inf, b - lam - de)
            sin = min(1.0, et / g); cos = np.sqrt(1 - sin ** 2)
            ct_low = float(max(0.0, np.sqrt(ctw) * cos - sin) ** 2)
        lemol = V[:nle:2, s] ** 2 + V[1:nle:2, s] ** 2
        top = np.argsort(-lemol)[:5]
        ctp = V[nle:, s] ** 2; topp = np.argsort(-(ctp[0::2] + ctp[1::2]))[:3]
        states.append(dict(state=s + 1, E_meV=lam, first_order_meV=de, residual_meV=et,
                           residual_window=[lam - et, lam + et], upper_bound_meV=U[s],
                           lower_bound_split_meV=float(L_split[s]),
                           kato_temple_window=list(kt) if kt else None, ct_weight=ctw, ct_weight_lower_bound=ct_low,
                           top_molecules=[[int(m), float(lemol[m])] for m in top],
                           top_ct_pairs=[[int(p), float(ctp[2 * p] + ctp[2 * p + 1])] for p in topp]))
    order = []
    for s in range(nstates - 1):
        A, B = states[s]["kato_temple_window"], states[s + 1]["kato_temple_window"]
        order.append(bool(A and B and A[1] < B[0]))
    return dict(states=states, ordering_certified=order, offdiag_norm_meV=nO, cluster_residual_meV=cluster,
                eigvecs=V[:, :nstates], eigvals=w[:nstates])


def scores(Hd, V, weights, S, mono):
    """First-order bound reduction for every pair (if its TDDFT block were inserted) and every molecule (monomer TDDFT)."""
    er, ec, ev, ecl, ep, nle = Hd["er"], Hd["ec"], Hd["ev"], Hd["ecl"], Hd["ep"], Hd["nle"]
    M = S.EPS_MEAS
    meas = {"coupling J": M["J"], "LE-CT": M["lect"], "CT energy": M["ct"], "CT-CT": M["ctct"], "neighbour shift": M["shift"],
            "S1-S2 mixing": M["intra"]}
    fac = np.where(er == ec, 1.0, 2.0)
    newbar = np.array([meas.get(c, e) for c, e in zip(ecl, ev)])
    gain = np.maximum(ev - newbar, 0.0)
    site = ecl == "site energy"; sgain = np.where(site, np.maximum(ev - M["site"], 0.0), 0.0)
    pair_score = np.zeros(Hd["npair"]); mol_score = np.zeros(Hd["ns"])
    for s, wgt in enumerate(weights):
        if wgt <= 0: continue
        x = np.abs(V[:, s]); con = fac * x[er] * x[ec]
        m = (ep >= 0) & ~site; np.add.at(pair_score, ep[m], wgt * gain[m] * con[m])
        np.add.at(mol_score, er[site] // 2, wgt * sgain[site] * con[site])
    for n in Hd["measured_pairs"]: pair_score[n] = -1
    for mlc in mono: mol_score[mlc] = -1
    return pair_score, mol_score


def model_block(Hd, n, P):
    """The model's own 6x6 block of pair n and monomer energies (for consistency tests)."""
    i, j = int(P[n, 0]), int(P[n, 1]); nle = Hd["nle"]
    idx = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1, nle + 2 * n, nle + 2 * n + 1]; pos = {g: q for q, g in enumerate(idx)}
    B = np.zeros((6, 6)); er, ec, v, ep, cl = Hd["er"], Hd["ec"], Hd["val"], Hd["ep"], Hd["ecl"]
    mono = {}
    for m in (i, j):
        mono[m] = [float(v[(ep == -1) & (er == 2 * m + t) & (ec == 2 * m + t)].sum()) for t in (0, 1)]
    for r, c, x, p in zip(er, ec, v, ep):
        if p == n and r in pos and c in pos:
            B[pos[r], pos[c]] += x
            if r != c: B[pos[c], pos[r]] += x
    for q, m in ((0, i), (2, j)):
        for t in (0, 1): B[q + t, q + t] += mono[m][t]
    return B, mono


def model_check(Hd0, mono, blocks, P, S):
    """Compare every measured element with the model's value and its bar. Returns rows and per-class bar factors
    (floor = largest |measured - model| of that kind). Unmeasured bars below the floor are raised to it, the same
    held-out-max rule that set the bars in the first place."""
    rows = []
    er, ec, ev, ep, cl = Hd0["er"], Hd0["ec"], Hd0["ev"], Hd0["ep"], Hd0["ecl"]
    for n, blk in blocks.items():
        i, j = int(P[n, 0]), int(P[n, 1])
        if i not in mono or j not in mono: continue
        Hm = np.asarray(blk["H"], float); cap = np.asarray(blk["cap"])
        B, mmod = model_block(Hd0, n, P)
        bar = np.zeros((6, 6)); nle = Hd0["nle"]
        idx = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1, nle + 2 * n, nle + 2 * n + 1]; pos = {g: q for q, g in enumerate(idx)}
        for r, c, e, p in zip(er, ec, ev, ep):
            if p == n and r in pos and c in pos: bar[pos[r], pos[c]] += e; bar[pos[c], pos[r]] = bar[pos[r], pos[c]]
        ok_le = [cap[q] >= S.CAP_MIN_LE and abs(mono[(i, i, j, j)[q]].get("dipole_cos", [1, 1])[q % 2]) >= 0.5 for q in range(4)]
        ok_ct = [cap[4] >= S.CAP_MIN_CT, cap[5] >= S.CAP_MIN_CT]
        for q in (0, 1):                                        # CT gauge is local: match its sign to the model
            if ok_ct[q]:
                v = [(Hm[l, 4 + q], B[l, 4 + q]) for l in range(4) if ok_le[l]]
                if v and sum(a * b for a, b in v) < 0: Hm[:, 4 + q] *= -1; Hm[4 + q, :] *= -1
        def add(kind, a, b):
            meas, mod, e = Hm[a, b], B[a, b], bar[a, b]
            if a == b and a < 4:                                # neighbour shift: block diagonal minus monomer energy
                m_ = (i, i, j, j)[a]; meas = meas - mono[m_]["E"][a % 2]; mod = mod - mmod[m_][a % 2]
            rows.append(dict(pair=int(n), element=kind, rows=[a, b], measured=float(meas), model=float(mod), bar=float(e),
                             error=float(meas - mod), inside=bool(abs(meas - mod) <= e)))
        for a in range(4):
            if ok_le[a]: add("neighbour shift", a, a)
        for a, b in ((0, 1), (2, 3)):
            if ok_le[a] and ok_le[b]: add("S1-S2 mixing", a, b)
        for a in (0, 1):
            for b in (2, 3):
                if ok_le[a] and ok_le[b]: add("coupling J", a, b)
        for q in (0, 1):
            if ok_ct[q]:
                add("CT energy", 4 + q, 4 + q)
                for l in range(4):
                    if ok_le[l]: add("LE-CT", l, 4 + q)
        if all(ok_ct): add("CT-CT", 4, 5)
    fac = {}
    for r in rows:
        fac[r["element"]] = max(fac.get(r["element"], 0.0), abs(r["error"]))
    return rows, fac


def certify_dominant_tail(Hd, nstates, cap_by_kind, tau=1e-3, measured_site_mols=()):
    """Deterministic window for each state: measured elements keep their (numerical) bars; every unmeasured element
    gets the hard cap of its kind (largest film error seen). Reports which unmeasured elements dominate
    (weight |x_i||x_j| >= tau): the stopping rule needs that list empty."""
    H, er, ec, ev, ecl, meas, nle = Hd["H"], Hd["er"], Hd["ec"], Hd["ev"], Hd["ecl"], Hd["meas"], Hd["nle"]
    site_meas = np.array([(cl == "site energy") and ((r // 2) in set(measured_site_mols)) for cl, r in zip(ecl, er)])
    unmeas = (~meas) | ((ecl == "site energy") & ~site_meas)
    bar = np.where(unmeas, [max(e, cap_by_kind.get(cl, e)) for e, cl in zip(ev, ecl)], ev)
    w, V = lowest(H, nstates)
    Es = sp.coo_matrix((bar, (er, ec)), shape=H.shape).tocsr(); Es = (Es + Es.T - sp.diags(Es.diagonal())).tocsr()
    out = []
    for s_ in range(nstates):
        x = np.abs(V[:, s_]); wt = x[er] * x[ec]
        dom = np.where(unmeas & (wt >= tau) & (bar > 0))[0]
        eta = float(np.linalg.norm(Es @ x))
        fac = np.where(er == ec, 1.0, 2.0)
        out.append(dict(state=s_ + 1, E_meV=float(w[s_]), window_meV=eta, first_order_meV=float(np.sum(fac * bar * wt)),
                        ct_weight=float((V[nle:, s_] ** 2).sum()), n_dominant_unmeasured=len(dom),
                        dominant_unmeasured=[(str(ecl[q]), int(Hd["ep"][q]), int(er[q]), int(ec[q]), float(wt[q])) for q in dom[np.argsort(-wt[dom])][:20]],
                        top_molecule=int(np.argmax(V[:nle:2, s_] ** 2 + V[1:nle:2, s_] ** 2))))
    return out, V
