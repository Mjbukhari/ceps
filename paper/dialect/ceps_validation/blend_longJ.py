# His TDDFT blend model (rebuild of blend_rebuild.py) with and without long-range J outside the 341-pair list.
import sys, glob, json, pickle, numpy as np
featp, sheet, zipdir, refdir, out = sys.argv[1:6]
HA = 27.211386; BOHR = 0.52917721
F, G = pickle.load(open(featp, 'rb')); mols, pairs = pickle.load(open(sheet, 'rb'))
N = len(mols); pidx = {(p['i'], p['j']): p for p in pairs}; P = sorted(pidx)
for k in P:  # dispersion sum, all atoms, Angstrom
    A = np.vstack([mols[k[0]]['C'], mols[k[0]]['H']]); B_ = np.vstack([mols[k[1]]['C'], mols[k[1]]['H']])
    F[k]['r6'] = float((np.linalg.norm(A[:, None] - B_[None], axis=-1) ** -6).sum())
blocks = {}
for f in glob.glob(zipdir + '/**/pair_*.npz', recursive=True):
    n = f.split('/')[-1]; blocks[(int(n[5:9]), int(n[10:14]))] = dict(np.load(f))
BLIND = [(10, 20), (46, 48), (97, 98)]; TRAIN = sorted(k for k in blocks if k not in BLIND)
ref = {n: dict(np.load(f'{refdir}/ref_mono_{n}rings.npz')) for n in (4, 5)}
mono_e = np.array([ref[mols[m]['n_rings']]['e'][:2] for m in range(N)]) * HA * 1000   # meV
def oh(a, b): v = np.zeros(4); v[{(5, 5): 0, (5, 4): 1, (4, 5): 2, (4, 4): 3}[(a, b)]] = 1; return v
def feat(r, c, k):
    f = F[k]; nA, nB = f['nA'], f['nB']; ex = lambda i: (nA, nB) if i in (0, 1) else (nB, nA)
    s2 = f['Shh'] ** 2 + f['Sll'] ** 2
    if r == c and r < 4: return np.r_[oh(*ex(r)), s2, f['shA'] if r < 2 else f['shB'], f['r6']]
    if r == c: return np.r_[oh(nA, nB), f['Vhe_AB'], f['Vq_AB']] if r == 4 else np.r_[oh(nB, nA), f['Vhe_BA'], f['Vq_BA']]
    if r < 4 and c < 4 and (r < 2) == (c < 2): return oh(*ex(r))
    if r < 4 and c < 4: return np.r_[1, f['Jc'], f['Shh'] * f['Sll'], f['Shl'] * f['Slh']]
    if r < 4:
        s = r % 2
        x = (f['eA'][s] if c == 4 else f['hA'][s]) if r < 2 else (f['hB'][s] if c == 4 else f['eB'][s])
        return x * oh(*ex(r))
    return np.r_[oh(nA, nB), f['Shh'] * f['Sll'], f['Shl'] * f['Slh']]
ELEM = [(r, c) for r in range(6) for c in range(r, 6)]
def cls(r, c):
    if r == c: return 'site' if r < 4 else 'E_CT'
    if r < 4 and c < 4: return 'intra' if (r < 2) == (c < 2) else 'J'
    return 'LE-CT' if r < 4 else 'CT-CT'
Bk = {k: blocks[k]['H'] * HA * 1000 for k in blocks}
def fit(e, tr): return np.linalg.lstsq(np.array([feat(*e, k) for k in tr]), np.array([Bk[k][e] for k in tr]), rcond=None)[0]
W = {e: fit(e, TRAIN) for e in ELEM}
LOO = {e: [] for e in ELEM}
for k in TRAIN:
    tr = [t for t in TRAIN if t != k]
    for e in ELEM: LOO[e].append(feat(*e, k) @ fit(e, tr) - Bk[k][e])
EPS = {e: float(np.max(np.abs(v))) for e, v in LOO.items()}; RMS = {e: float(np.sqrt(np.mean(np.square(v)))) for e, v in LOO.items()}
res = {'loo_mae': {}}
for e in ELEM: res['loo_mae'].setdefault(cls(*e), []).append(np.abs(LOO[e]))
res['loo_mae'] = {c: float(np.mean(np.concatenate(v))) for c, v in res['loo_mae'].items()}
pblock = {}
for k in P:
    if k in blocks: pblock[k] = Bk[k]
    else:
        b = np.zeros((6, 6))
        for e in ELEM: b[e] = b[e[::-1]] = feat(*e, k) @ W[e]
        pblock[k] = b
pred = [k for k in P if k not in blocks]
nLE = 2 * N; cti = {}
for k in P: cti[k] = (nLE + 2 * len(cti), nLE + 2 * len(cti) + 1)
dim = nLE + 2 * len(P)
def gi(k): i, j = k; return [2 * i, 2 * i + 1, 2 * j, 2 * j + 1, cti[k][0], cti[k][1]]
def assemble(pb, longJ=None):
    H = np.zeros((dim, dim)); H[np.arange(nLE), np.arange(nLE)] = mono_e.ravel()
    for k, b in pb.items():
        idx = gi(k); sub = b.copy()
        for blk, m in ((slice(0, 2), k[0]), (slice(2, 4), k[1])):   # same-molecule part: two-body shift
            sub[blk, blk] = sub[blk, blk] - np.diag(mono_e[m])
        H[np.ix_(idx, idx)] += sub
    if longJ is not None:
        for (i, j), Jm in longJ.items():
            H[2 * i:2 * i + 2, 2 * j:2 * j + 2] += Jm; H[2 * j:2 * j + 2, 2 * i:2 * i + 2] += Jm.T
    return H
# ---- long-range J: transition-charge Coulomb between all LE pairs of molecules outside the list
def coulJ(qa, xa, qb, xb):
    r = np.linalg.norm(xa[:, None] - xb[None], axis=-1) / BOHR; return float(qa @ (1 / r) @ qb) * HA * 1000
far = [(i, j) for i in range(N) for j in range(i + 1, N) if (i, j) not in pidx]
Jc_far = {}
for (i, j) in far:
    a, b = G[i], G[j]; qa = [a['qt'], a['qt1']]; qb = [b['qt'], b['qt1']]
    Jc_far[(i, j)] = np.array([[coulJ(qa[s], a['xyz'], qb[t], b['xyz']) for t in (0, 1)] for s in (0, 1)])
# far-field scale: slope of J vs Jc on the TDDFT training pairs (J model coefficient of Jc)
bJ = float(W[(0, 2)][1])
res['far_pairs'] = len(far); res['far_scale_from_J_model'] = bJ
def analyse(tag, longJ, eps_far):
    H = assemble(pblock, longJ); w, V = np.linalg.eigh(H); X = V[:, :3]
    st = []
    for s in range(3):
        v = V[:, s]; wm = np.array([(v[2 * m:2 * m + 2] ** 2).sum() for m in range(N)])
        for k in P: wm[k[0]] += (v[cti[k][0]] ** 2 + v[cti[k][1]] ** 2) / 2; wm[k[1]] += (v[cti[k][0]] ** 2 + v[cti[k][1]] ** 2) / 2
        top = np.argsort(-wm)[:15]
        st.append(dict(E=float(w[s]), ct=float((v[nLE:] ** 2).sum()), pr=float(1 / (wm ** 2).sum()), npen_top15=int(sum(mols[m]['n_rings'] == 5 for m in top))))
    def contrib(k):
        idx = gi(k); x = X[idx]; c = np.zeros(3); va = np.zeros(3)
        for (r, cc) in ELEM:
            fac = 1 if r == cc else 2; c += fac * np.abs(x[r]) * np.abs(x[cc]) * EPS[(r, cc)]; va += RMS[(r, cc)] ** 2 * (fac * x[r] * x[cc]) ** 2
        return c, va
    C = {}; Vr = {}
    for k in pred: C[k], Vr[k] = contrib(k)
    farb = np.zeros(3)
    if longJ is not None and eps_far:
        for (i, j), Jm in longJ.items():
            for s in (0, 1):
                for t in (0, 1): farb += 2 * np.abs(X[2 * i + s]) * np.abs(X[2 * j + t]) * eps_far * abs(Jm[s, t])
    tot = sum(C.values()) + farb; vtot = sum(Vr.values())
    eta = {k: C[k].sum() for k in pred}
    def curve(order):
        rem = tot.copy(); o = [rem.max()]
        for k in order: rem = rem - C[k]; o.append(rem.max())
        return np.array(o)
    def bandc(order, n=40):
        v = vtot.copy()
        for k in order[:n]: v = v - Vr[k]
        return float(2 * np.sqrt(max(v.max(), 0)))
    orders = {'cert': sorted(pred, key=lambda k: -C[k].max()), 'com': sorted(pred, key=lambda k: pidx[k]['dcom']), 'atom': sorted(pred, key=lambda k: pidx[k]['dall'])}
    sel = {}
    for n_, o in orders.items():
        c = curve(o); sel[n_] = dict(at=[float(c[i]) for i in (0, 20, 40, 80)], cross={str(t): (int(np.argmax(c < t)) if (c < t).any() else None) for t in (100, 60, 40)}, curve=c[:81].tolist())
    rng = np.random.default_rng(0); R = np.array([curve([pred[q] for q in rng.permutation(len(pred))]) for _ in range(50)])
    for n_, o in orders.items(): sel[n_]['band40'] = bandc(o)
    sel['random_band40'] = float(np.mean([bandc([pred[q] for q in np.random.default_rng(s_).permutation(len(pred))]) for s_ in range(50)]))
    sel['random'] = dict(at=[float(R.mean(0)[i]) for i in (0, 20, 40, 80)], curve=R.mean(0)[:81].tolist(), lo=np.percentile(R, 10, 0)[:81].tolist(), hi=np.percentile(R, 90, 0)[:81].tolist())
    sel['top20_PP'] = int(sum(F[k]['kind'] == 'PP' for k in sorted(pred, key=lambda k: -eta[k])[:20]))
    def nfrac(o, f): s = np.cumsum([eta[k] for k in o]); return int(np.argmax(s >= f * s[-1])) + 1
    eo = sorted(pred, key=lambda k: -eta[k])
    sel['n90'] = dict(cert=nfrac(eo, .9), com=nfrac(orders['com'], .9), atom=nfrac(orders['atom'], .9)); sel['n50'] = nfrac(eo, .5)
    frenkel = np.linalg.eigvalsh(H[:nLE, :nLE])[:3]
    r = dict(states=st, bound_states=tot.tolist(), far_part_of_bound=farb.tolist(), band95=float(2 * np.sqrt(vtot.max())), selection=sel, frenkel_err=(frenkel - w[:3]).tolist())
    res[tag] = r; return H
H0 = assemble(pblock); np.save(out + '_H_base.npy', H0)
analyse('base', None, 0)
# per-state scale factors c_s (J_st = c_s c_t Jc_st): LE0 from the TDDFT J model slope, or from the exact/Mulliken
# transition-dipole ratio; LE1 from its own dipole ratio (per species), computed in mu_check.py
MU = {5: (1.520, 0.742), 4: (1.499, 0.668)}
def scaled(c0mode):
    LJ = {}
    for (i, j), v in Jc_far.items():
        ci = [np.sqrt(bJ) if c0mode == 'model' else np.sqrt(MU[mols[i]['n_rings']][0]), np.sqrt(MU[mols[i]['n_rings']][1])]
        cj = [np.sqrt(bJ) if c0mode == 'model' else np.sqrt(MU[mols[j]['n_rings']][0]), np.sqrt(MU[mols[j]['n_rings']][1])]
        LJ[(i, j)] = np.outer(ci, cj) * v
    return LJ
for tag, LJ, epsf in (('longJ', scaled('model'), 0.10), ('longJ_nobar', scaled('model'), 0.0), ('longJ_dipole', scaled('dipole'), 0.10)):
    Hl = analyse(tag, LJ, epsf); np.save(out + f'_H_{tag}.npy', Hl)
    res[tag]['far_J_max'] = float(max(np.abs(v).max() for v in LJ.values())); res[tag]['far_J_gt5'] = int(sum(np.abs(v[0, 0]) > 5 for v in LJ.values()))
pickle.dump(cti, open(out + '_cti.pkl', 'wb'))
json.dump(res, open(out + '.json', 'w'), indent=1)
print('LOO', {c: round(v, 2) for c, v in res['loo_mae'].items()}, 'far pairs', len(far), 'J-model Jc slope %.3f' % bJ)
for tag in ('base', 'longJ', 'longJ_nobar', 'longJ_dipole'):
    r = res[tag]; s = r['selection']
    print(tag, 'E', [round(x['E'], 1) for x in r['states']], 'CT', [round(x['ct'], 2) for x in r['states']], 'PR', [round(x['pr'], 1) for x in r['states']], 'pen15', [x['npen_top15'] for x in r['states']])
    print('   bound', np.round(r['bound_states'], 1), 'far part', np.round(r['far_part_of_bound'], 1), 'band95 %.1f' % r['band95'], 'frenkel', np.round(r['frenkel_err'], 0))
    print('   cert', np.round(s['cert']['at'], 1), s['cert']['cross'], '| com', np.round(s['com']['at'], 1), s['com']['cross'], '| atom', np.round(s['atom']['at'], 1), '| random', np.round(s['random']['at'], 1), '| n90', s['n90'], 'n50', s['n50'])
    if 'far_J_max' in r: print('   far J max %.1f meV, pairs with |J00|>5: %d' % (r['far_J_max'], r['far_J_gt5']))
