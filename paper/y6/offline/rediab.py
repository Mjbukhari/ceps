"""Re-diabatize every measured film pair from the full Unity results (raw/mono, raw/dimer) with multi-channel CT
references and Loewdin partitioning of S3/S4. Usage: python rediab.py <results dir> <out json>"""
import sys, glob, os, json, numpy as np
sys.path.insert(0, '/home/user/y6off')
from load import FILM, P
from y6ceps import diab, diab_mc
from y6ceps.model import certify_v8 as C
LAM_REF, WIN = 1600.0, (1350.0, 1900.0)          # meV: where the lowest film states live
CT_MIN = 0.3
R = sys.argv[1]; out = {}
def model_dip(m):
    XA = np.array([x for _, x in C.PL.place(FILM["Cw"][m])[0]]); return [C.DQ[k] @ XA for k in (0, 1)]
for f in sorted(glob.glob(os.path.join(R, 'raw', 'dimer', 'fpair_*.npz'))):
    n = int(os.path.basename(f)[6:11]); i, j = int(P[n, 0]), int(P[n, 1])
    fa, fb = os.path.join(R, 'raw', 'mono', f'fmol_{i:05d}.npz'), os.path.join(R, 'raw', 'mono', f'fmol_{j:05d}.npz')
    if not (os.path.exists(fa) and os.path.exists(fb)): continue
    D, A, B = diab.load(f), diab.load(fa), diab.load(fb)
    r = diab_mc.effective_block(D, A, B, '6-31g', LAM_REF, ct_min=CT_MIN)
    Ed = np.sort(D['E'] * 27211.386)
    ctc = [r['ctinfo']['CT_AB_1']['cap'], r['ctinfo']['CT_BA_1']['cap']]
    present = [c >= CT_MIN for c in ctc]
    H = r['H'].copy(); keep = ~np.isnan(np.diag(H)); present = [bool(keep[4]), bool(keep[5])]
    ev = np.linalg.eigvalsh(H[np.ix_(keep, keep)])
    spec = float(max(np.min(np.abs(Ed - x)) for x in ev[:3]))
    slope = max(r['slope_bound'](WIN[0]), r['slope_bound'](WIN[1]))
    eps = spec + slope + 0.5
    sA, cA = diab.le_sign(A, model_dip(i)); sB, cB = diab.le_sign(B, model_dip(j))
    sg = np.array(sA + sB + [1, 1], float); Hf = H * np.outer(sg, sg)
    for q in (0, 1):
        if not present[q]: Hf[4 + q, :] = np.nan; Hf[:, 4 + q] = np.nan
    out[n] = dict(H=np.where(np.isnan(Hf), None, Hf).tolist(), cap=r['cap'], ct_present=present, eps=eps, spectrum_err_meV=spec,
                  slope_bound_meV=slope, ct_capture=ctc, q_min_meV=r['q_min'], dipole_cos=cA + cB, mol_a=i, mol_b=j)
    print(n, 'CT capture', np.round(ctc, 2), 'spectrum err %.1f slope %.1f -> bar %.1f meV' % (spec, slope, eps), flush=True)
json.dump({str(k): v for k, v in out.items()}, open(sys.argv[2], 'w'), indent=1)
