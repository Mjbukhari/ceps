# Three lowest film states from each model's couplings, against the TDDFT Hamiltonian.
# Rival models get the true sign of every coupling (they predict magnitudes); training pairs are exact for all models.
import sys, re, json, numpy as np
from scipy.linalg import eigh
setp, eet, pcmp, pref, out = sys.argv[1:6]
d = np.load(setp); Jg = d['Jg']; P = d['pair']
rows = [l.rstrip('\n').split('\t') for l in open(eet)][1:]; w = {}
for r in rows:
    a, b = map(int, re.match(r'Dimer\d+_M(\d+)_M(\d+)', r[1]).groups()); v = [float(x) for x in r[2:10]]
    for mi, val in ((a, v[5] - v[0] / 2), (b, v[5] + v[0] / 2)): w.setdefault(mi, []).append(val)
site = np.array([np.mean(w[i]) for i in range(1, max(w) + 1)])
def low(Jv):
    H = np.diag(site); H[P[:, 0], P[:, 1]] = Jv; H[P[:, 1], P[:, 0]] = Jv; return eigh(H, eigvals_only=True, subset_by_index=[0, 2])
wt = low(Jg); POOL = np.setdiff1d(np.arange(len(Jg)), np.load(pref + '_test.npy'))
res = {}
for m in ('krr', 'ani'):
    for s in (27, 3500):
        p = np.load(f'{pref}_{m}_{s}_0.npy'); tr = np.random.default_rng(100).choice(np.random.default_rng(1).permutation(len(Jg))[1427:], s, replace=False)
        Jv = np.sign(Jg) * np.abs(p); Jv[tr] = Jg[tr]; res[f'{m}_{s}'] = np.abs(low(Jv) - wt).tolist(); res[f'E_{m}_{s}'] = low(Jv).tolist()
c = np.load(pcmp)
for s in (0, 15): res[f'ceps_{s}'] = np.abs(c[f'w{s}'][:3] - c['wt'][:3]).tolist(); res[f'cepsb_{s}'] = c[f'b{s}'].tolist(); res[f'E_ceps_{s}'] = c[f'w{s}'][:3].tolist()
res['E_tddft'] = wt.tolist()
json.dump(res, open(out, 'w'), indent=1); print({k: np.round(v, 2).tolist() for k, v in res.items()})
