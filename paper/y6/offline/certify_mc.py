"""Recertify the Y6 film with the multi-channel pair blocks, refolding S3/S4 at each state's own energy.
Measured-element bar = numerical bar (EPS_MEAS) + exact Loewdin slope bound over the state's window."""
from load import *
import json, sys
MC = json.load(open('/mnt/project-files/y6-results/unity_extract/film_pair_blocks_mc.json'))
MM = json.load(open('/mnt/project-files/y6-results/unity_extract/film_monomers_full.json'))
caps = {'CT energy': 662., 'neighbour shift': 198., 'coupling J': 62., 'LE-CT': 145., 'S1-S2 mixing': 72., 'CT-CT': 4., 'site energy': 527.}
WANT = ("LE_A1", "LE_A2", "LE_B1", "LE_B2", "CT_AB_1", "CT_BA_1")
NUM = float(__import__("os").environ.get("NUM", "1.0"))
S.EPS_MEAS["site"] = NUM
def fold(v, lam, half):
    F = np.array(v['full_block']); lab = v['full_labels']
    P = [lab.index(x) for x in WANT if x in lab]; Q = [q for q in range(len(lab)) if q not in P]
    Hpp, Hpq, Hqq = F[np.ix_(P, P)], F[np.ix_(P, Q)], F[np.ix_(Q, Q)]
    q = np.linalg.eigvalsh(Hqq).min(); nV2 = np.linalg.norm(Hpq, 2) ** 2
    He = Hpp - Hpq @ np.linalg.solve(Hqq - lam * np.eye(len(Q)), Hpq.T); He = 0.5 * (He + He.T)
    lo = lam - half
    slope = nV2 * half / ((q - lam - half) * (q - lam)) if q - lam - half > 0 else 1e9
    H6 = np.full((6, 6), np.nan); idx = [WANT.index(lab[p]) for p in P]; H6[np.ix_(idx, idx)] = He
    a, b = v['mol_a'], v['mol_b']
    sg = np.array(MM[str(a)]['sign'] + MM[str(b)]['sign'] + [1, 1], float)
    return H6 * np.outer(sg, sg), slope
def blocks_at(lam, half):
    out = {}
    for k, v in MC.items():
        H6, sl = fold(v, lam, half)
        out[int(k)] = dict(H=np.where(np.isnan(H6), np.nan, H6), cap=v['cap'], ct_present=v['ct_present'], eps=NUM + sl)
    return out
mono = {int(m): dict(E=v['E_meV'][:2]) for m, v in MM.items()}
if __name__ == '__main__':
    # check: folding at 1600 reproduces the stored blocks
    v = MC['13126']; H6, _ = fold(v, 1600.0, 0.0); Hs = np.array([[np.nan if x is None else x for x in r] for r in v['H']])
    print('refold check max diff', np.nanmax(np.abs(H6 - Hs)))
    res = {}
    for st in [int(c) for c in __import__("os").environ.get("STATES","123")]:
        lam, half = 1600.0, 150.0
        for it in range(4):
            Hd = FM.build(FILM, mono, blocks_at(lam, half), S)
            out, V = FM.certify_dominant_tail(Hd, 3, caps, 1e-3, measured_site_mols=list(mono))
            o = out[st - 1]
            print(f'state {st} iter {it}: lam {lam:.0f} half {half:.0f} -> E {o["E_meV"]:.0f} window {o["window_meV"]:.0f} first-order {o["first_order_meV"]:.0f} CT {o["ct_weight"]:.2f} mol {o["top_molecule"]} dominant unmeasured {o["n_dominant_unmeasured"]}', flush=True)
            lam, half = o['E_meV'], min(max(o['window_meV'], 20.0), 300.0)
        res[st] = o
    json.dump(res, open('cert_mc.json', 'w'), indent=1, default=str)
