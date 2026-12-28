# Ren, Chen and Liu (JPCL 2025) aggregate Hamiltonians: their network against their reference exciton model,
# and the network corrected by CEPS with 1 or 2 certificate-selected pair blocks recomputed per aggregate.
# Error scales per element type come from their dimer test set (as in checks/net_cert.py).
import sys, itertools, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])               # ceps-package/src
from ceps.io.ren import read_aggregates, parse_label
root, out = sys.argv[2], sys.argv[3]
SETS = {'Pr': ('oos-perylene', 'PrDim-test'), 'Tt': ('oos-tetracene', 'TtDim-test')}
K = 4
def align(Hp, Ht):
    n = Hp.shape[-1]; S = np.array(list(itertools.product([1, -1], repeat=n - 1)), float); S = np.hstack([np.ones((len(S), 1)), S])
    o = np.empty_like(Hp)
    for c in range(len(Hp)):
        best = None; bv = np.inf
        for blk in np.array_split(S, max(1, len(S) // 4096)):
            v = np.abs(blk[:, :, None] * Ht[c][None] * blk[:, None, :] - Hp[c][None]).sum((1, 2))
            i = int(np.argmin(v))
            if v[i] < bv: bv, best = v[i], blk[i]
        o[c] = best[:, None] * Ht[c] * best[None, :]
    return o                                   # reference in the network's sign gauge
res = {}
for mol, (folder, dimtest) in SETS.items():
    ref = pd.read_csv(f'{root}/{folder}/{dimtest}-reference.csv', index_col=0); pr = pd.read_csv(f'{root}/{folder}/{dimtest}-predicted.csv', index_col=0)
    rms = lambda c: float(np.sqrt(((pr[c] - ref[c]) ** 2).mean()))
    S = {'LE': rms('1e(1)'), 'CT': rms('1+2-')}
    def fitlin(cols):
        e = np.concatenate([np.abs(pr[c] - ref[c]) for c in cols]); a = np.concatenate([np.abs(pr[c]) for c in cols])
        co = np.linalg.lstsq(np.c_[np.ones(len(a)), a], e, rcond=None)[0]; return max(co[0], 0.5), co[1]
    LIN = {'J': fitlin(['1e(1)2e(1)']), 'LECT': fitlin(['1e(1)1+2-', '1e(1)1-2+'])}
    for size in ('Dim', 'Tri', 'Tet'):
        pre = f'o{mol}{size}'
        try: A = read_aggregates(f'{root}/{folder}', pre, coordinates=False)
        except FileNotFoundError: continue
        if A.predicted is None or A.reference is None: continue
        Pn, T = A.predicted, align(A.predicted, A.reference); labs = A.labels; n = len(labs); N = len(Pn)
        kinds = [parse_label(l)[0] for l in labs]; pairs = A.pairs(); masks = [A.pair_mask(p) for p in pairs]
        Sm = np.zeros((N, n, n))
        for a in range(n):
            for b in range(n):
                if a == b: Sm[:, a, b] = S[kinds[a]]
                elif kinds[a] == kinds[b] == 'LE': Sm[:, a, b] = LIN['J'][0] + LIN['J'][1] * np.abs(Pn[:, a, b])
                elif kinds[a] != kinds[b]: Sm[:, a, b] = LIN['LECT'][0] + LIN['LECT'][1] * np.abs(Pn[:, a, b])
        lt = np.linalg.eigvalsh(T)[:, :K]
        X = np.linalg.eigh(Pn)[1][:, :, :K]
        eta = np.zeros((N, len(pairs)))
        for j, m in enumerate(masks):
            for k in range(K):
                xx = np.abs(X[:, :, k])[:, :, None] * np.abs(X[:, :, k])[:, None, :]
                eta[:, j] += (Sm * m[None] * xx).sum((1, 2))
        order = np.argsort(-eta, 1)
        err = {}
        for nk in range(len(pairs) + 1):
            H = Pn.copy()
            for c in range(N):
                for j in order[c, :nk]: H[c][masks[j]] = T[c][masks[j]]
            err[nk] = np.abs(np.linalg.eigvalsh(H)[:, :K] - lt)
        res[pre] = dict(npairs=len(pairs), err={k: v.mean(0).tolist() for k, v in err.items()}, emax3={k: float(v[:, :3].max(1).mean()) for k, v in err.items()})
        print(pre, len(pairs), 'pairs; network MAE per state', np.round(err[0].mean(0), 2), '| +1', np.round(err[1].mean(0), 2), '| +2', np.round(err[min(2, len(pairs))].mean(0), 2), '| emax3', [round(res[pre]['emax3'][k], 2) for k in sorted(err)], flush=True)
import json; json.dump(res, open(out, 'w'), indent=1)
