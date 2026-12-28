# CEPS validation on the DIALECT blend: exact pair blocks known for all 341 pairs.
import sys, pickle, json, numpy as np
alp, featp, sheet, out = sys.argv[1:5]
D = pickle.load(open(alp, 'rb')); F, G = pickle.load(open(featp, 'rb')); mols, pairs = pickle.load(open(sheet, 'rb'))
Ha, le, ct = D['H'], D['le'], D['ct']; N = len(mols)
BLIND = [(10, 20), (46, 48), (97, 98)]
TRAIN = [(7,17),(28,38),(42,43),(65,66),(68,78),(75,77)]  # placeholder, replaced below
TRAIN = sorted(set(map(tuple, json.load(open(sys.argv[5])))) - set(BLIND)) if len(sys.argv) > 5 else TRAIN
P = [(p['i'], p['j']) for p in pairs]; pidx = {(p['i'], p['j']): p for p in pairs}
def g(k): i, j = k; return [le[(i, 0)], le[(i, 1)], le[(j, 0)], le[(j, 1)], ct[(i, j)], ct[(j, i)]]
B = {}
for k in P:
    b = Ha[np.ix_(g(k), g(k))].copy()
    for r in range(4): b[r, r] = 0.0   # site energies are per molecule in DIALECT: kept exact, outside the blocks
    B[k] = b
site = np.array([[Ha[le[(m, s)], le[(m, s)]] for s in (0, 1)] for m in range(N)])
def oh(a, b):
    v = np.zeros(4); v[{(5, 5): 0, (5, 4): 1, (4, 5): 2, (4, 4): 3}[(a, b)]] = 1; return v
def feat(r, c, k):  # his generic2 model, site rows omitted
    f = F[k]; nA, nB = f['nA'], f['nB']; ex = lambda i: (nA, nB) if i in (0, 1) else (nB, nA)
    if r == c: return np.r_[oh(nA, nB), f['Vhe_AB'], f['Vq_AB']] if r == 4 else np.r_[oh(nB, nA), f['Vhe_BA'], f['Vq_BA']]
    if r < 4 and c < 4 and (r < 2) == (c < 2): return oh(*ex(r))
    if r < 4 and c < 4: return np.r_[1, f['Jc'], f['Shh'] * f['Sll'], f['Shl'] * f['Slh']]
    if r < 4:
        s = r % 2
        x = (f['eA'][s] if c == 4 else f['hA'][s]) if r < 2 else (f['hB'][s] if c == 4 else f['eB'][s])
        return x * oh(*ex(r))
    return np.r_[oh(nA, nB), f['Shh'] * f['Sll'], f['Shl'] * f['Slh']]
ELEM = [(r, c) for r in range(6) for c in range(r, 6) if not (r == c and r < 4)]
def fit(e, train):
    X = np.array([feat(*e, k) for k in train]); y = np.array([B[k][e] for k in train])
    return np.linalg.lstsq(X, y, rcond=None)[0]
W = {e: fit(e, TRAIN) for e in ELEM}
pred = lambda e, k, w=None: feat(*e, k) @ (W[e] if w is None else w)
LOO = {e: [] for e in ELEM}
for k in TRAIN:
    tr = [t for t in TRAIN if t != k]
    for e in ELEM: LOO[e].append(pred(e, k, fit(e, tr)) - B[k][e])
EPS = {e: float(np.max(np.abs(v))) for e, v in LOO.items()}; RMS = {e: float(np.sqrt(np.mean(np.square(v)))) for e, v in LOO.items()}
def cls(r, c):
    if r == c: return 'E_CT'
    if r < 4 and c < 4: return 'intra' if (r < 2) == (c < 2) else 'J'
    return 'LE-CT' if r < 4 else 'CT-CT'
Bhat = {}
for k in P:
    b = np.zeros((6, 6))
    for e in ELEM: b[e] = b[e[::-1]] = pred(e, k)
    Bhat[k] = b
OTHERS = [k for k in P if k not in TRAIN]
res = dict(train=len(TRAIN), predicted=len(OTHERS))
# element-level check of the error-bar premise on every predicted pair (truth known)
ins = {}; errs = {}
for k in OTHERS:
    for e in ELEM:
        d = Bhat[k][e] - B[k][e]; c = cls(*e)
        ins.setdefault(c, [0, 0]); ins[c][0] += abs(d) <= EPS[e] + 1e-9; ins[c][1] += 1; errs.setdefault(c, []).append(abs(d))
res['elements_inside_bars'] = {c: [int(v[0]), int(v[1])] for c, v in ins.items()}
res['element_mae_pred'] = {c: float(np.mean(v)) for c, v in errs.items()}
res['element_max_pred'] = {c: float(np.max(v)) for c, v in errs.items()}
res['loo_mae'] = {}
for e in ELEM: res['loo_mae'].setdefault(cls(*e), []).append(np.mean(np.abs(LOO[e])))
res['loo_mae'] = {c: float(np.mean(v)) for c, v in res['loo_mae'].items()}
res['blind_inside'] = [int(sum(abs(Bhat[k][e] - B[k][e]) <= EPS[e] for k in BLIND for e in ELEM)), len(BLIND) * len(ELEM)]
# film assembly in CEPS structure
nLE = 2 * N; cti = {}
for k in P: cti[k] = (nLE + len(cti) * 2, nLE + len(cti) * 2 + 1)
dim = nLE + 2 * len(P)
def gi(k): i, j = k; return [2 * i, 2 * i + 1, 2 * j, 2 * j + 1, cti[k][0], cti[k][1]]
def assemble(blocks):
    H = np.zeros((dim, dim)); H[np.arange(nLE), np.arange(nLE)] = site.ravel()
    for k, b in blocks.items():
        idx = gi(k); H[np.ix_(idx, idx)] += b
    return H
Ht = assemble(B); wt = np.linalg.eigvalsh(Ht)[:3]
wfull = np.linalg.eigvalsh(Ha)[:3]
res['true_lowest3'] = wt.tolist(); res['full_dialect_minus_ceps_structure'] = (wfull - wt).tolist()
Emat = np.zeros((6, 6))
for e in ELEM: Emat[e] = Emat[e[::-1]] = EPS[e]
def certificate(known):
    blocks = {k: (B[k] if k in known else Bhat[k]) for k in P}
    Hh = assemble(blocks); w, V = np.linalg.eigh(Hh); X = V[:, :3]
    eta = {}; var = np.zeros(3); bwc = np.zeros(3); Ebig = np.zeros((dim, dim))
    for k in P:
        if k in known: continue
        idx = gi(k); x = X[idx]
        c = np.zeros(3)
        for e in ELEM:
            r, cc = e; fac = 1 if r == cc else 2
            c += fac * np.abs(x[r]) * np.abs(x[cc]) * EPS[e]
            var += RMS[e] ** 2 * (fac * x[r] * x[cc]) ** 2
        eta[k] = c; bwc += c; Ebig[np.ix_(idx, idx)] += Emat
    weyl = np.max(np.abs(np.linalg.eigvalsh(Ebig))) if len(eta) else 0.0
    err = np.abs(w[:3] - wt)
    return dict(err=err, bwc=bwc, band=2 * np.sqrt(var), weyl=weyl, eta=eta)
def loop(order_fn, steps):
    known = set(TRAIN); out = []
    for n in range(steps + 1):
        c = certificate(known)
        out.append(dict(n=n, err=c['err'].tolist(), bwc=c['bwc'].tolist(), band=c['band'].tolist(), weyl=float(c['weyl'])))
        if n == steps: break
        k = order_fn(c, known); known.add(k)
    return out
cert_order = lambda c, known: max(c['eta'], key=lambda k: c['eta'][k].sum())
dist = sorted(OTHERS, key=lambda k: pidx[k]['dall'])
dist_order = lambda c, known: next(k for k in dist if k not in known)
STEPS = int(sys.argv[6]) if len(sys.argv) > 6 else 60
res['cert'] = loop(cert_order, STEPS)
res['nearest_atom'] = loop(dist_order, STEPS)
rng = np.random.default_rng(0); rr = []
for t in range(5):
    perm = [OTHERS[q] for q in rng.permutation(len(OTHERS))]
    rr.append(loop(lambda c, known, perm=perm: next(k for k in perm if k not in known), STEPS))
res['random'] = rr
res['eps'] = {f'{r}{c}': v for (r, c), v in EPS.items()}
json.dump(res, open(out, 'w'), indent=1)
c0 = res['cert']
print('train', len(TRAIN), 'pred', len(OTHERS), 'true lowest3', np.round(wt, 1), 'full-minus-structure', np.round(wfull - wt, 3))
print('elements inside bars', res['elements_inside_bars'], 'blind', res['blind_inside'])
print('LOO MAE', {c: round(v, 2) for c, v in res['loo_mae'].items()}, 'pred MAE', {c: round(v, 2) for c, v in res['element_mae_pred'].items()})
viol = sum(any(e > b + 1e-9 for e, b in zip(s['err'], s['bwc'])) for s in c0); print('cert steps where some true error > first-order bound:', viol, '/', len(c0))
for s in c0[::10]: print(s['n'], 'err', np.round(s['err'], 2), 'bound', np.round(s['bwc'], 1), 'band', np.round(s['band'], 1), 'weyl', round(s['weyl'], 1))
