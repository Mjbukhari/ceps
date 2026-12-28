# Amorphous pentacene film (Packwood data, 800 molecules, 4,927 TDDFT couplings): reference against CEPS.
# CEPS couplings: the 12-pair model of the paper (pentacene-test/loop2.py, seed 0), saved as Jp in pent_parity.npz;
# its bar is the largest leave-one-out error of that fit (run_new_12_0.json).
import numpy as np, re, pickle, sys
from scipy.linalg import eigh
eet, parity, runjson, out = sys.argv[1:5]
import json
rows = [l.rstrip('\n').split('\t') for l in open(eet)][1:]
P = []; J = []; w = {}
for r in rows:
    k, a, b = map(int, re.match(r'Dimer(\d+)_M(\d+)_M(\d+)', r[1]).groups()); v = [float(x) for x in r[2:10]]
    for mi, val in ((a, v[5] - v[0] / 2), (b, v[5] + v[0] / 2)): w.setdefault(mi, []).append(val)
    P.append((a - 1, b - 1)); J.append(v[7])
N = max(w); site = np.array([np.mean(w[i]) for i in range(1, N + 1)]); P = np.array(P); J = np.array(J)
Jg = np.load(parity)['Jg']; assert np.allclose(np.abs(Jg), np.abs(J))
Z = np.load(parity); Jh = Z['Jp']; n = len(J); K = 3
eps = json.load(open(runjson))['eps']
def Hof(Jv): H = np.diag(site.astype(float)); H[P[:, 0], P[:, 1]] = Jv; H[P[:, 1], P[:, 0]] = Jv; return H
wt = eigh(Hof(Jg), eigvals_only=True)
known = np.zeros(n, bool); snaps = {}
for s in range(41):
    Jv = np.where(known, Jg, Jh); th, V = eigh(Hof(Jv))
    e = np.where(known, 0.0, eps); ax = np.abs(V[:, :K])
    Eps = np.zeros((N, N)); Eps[P[:, 0], P[:, 1]] = e; Eps[P[:, 1], P[:, 0]] = e
    b = np.diag(ax.T @ Eps @ ax)
    if s in (0, 3, 15, 40): snaps[s] = dict(w=th, b=b)
    eta = 2 * np.abs(V[P[:, 0], :K]) * np.abs(V[P[:, 1], :K]) * e[:, None]
    known[int(np.argmax(eta.max(1)))] = True
others = np.arange(n)
np.savez(out, J=Jg, Jh=Jh, eps=eps, site=site, wt=wt, **{f'w{s}': v['w'] for s, v in snaps.items()}, **{f'b{s}': v['b'] for s, v in snaps.items()})
r = np.corrcoef(Jh[others], Jg[others])[0, 1]
print('eps %.2f MAE %.3f r %.5f R2 %.5f' % (eps, np.abs(Jh - Jg)[others].mean(), r, 1 - ((Jh - Jg)[others] ** 2).sum() / ((Jg[others] - Jg[others].mean()) ** 2).sum()))
for s, v in snaps.items(): print(s, np.round(np.abs(v['w'][:3] - wt[:3]), 3), np.round(v['b'], 2))
