from exshift import *
SYM = FMJ['sym']
ALPHA = {'C': 1.334, 'N': 1.073, 'O': 0.837, 'H': 0.496, 'S': 2.926, 'F': 0.440}   # Thole atomic polarizabilities, A^3
AL = np.array([ALPHA[s] for s in SYM]) * A2B ** 3
def feats(i, j, im, side, t):
    xi = XYZ[i]; xj = XYZ[j] + IM[im]
    if side == 'B': i, j, xi, xj = j, i, xj, xi
    dq = np.array(MM[str(i)]['excitation_charge_change'][t]); q0 = np.array(MM[str(i)]['lowdin_charges'])
    qj = G[j]
    D = (xj[:, None, :] - xi[None, :, :]) * A2B; r = np.linalg.norm(D, axis=2)
    es = float(dq @ (1 / r).T @ qj)
    Fg = np.einsum('bad,a->bd', D / r[..., None] ** 3, q0); Fe = np.einsum('bad,a->bd', D / r[..., None] ** 3, q0 + dq)
    ind = float(-0.5 * np.sum(AL[:, None] * (Fe ** 2 - Fg ** 2)))
    dmu = np.linalg.norm(dq @ (xi * A2B))
    return es * H2, ind * H2, dmu
rows = []
for k, v in MC.items():
    n = int(k); i, j, im = int(PAIRS[n, 0]), int(PAIRS[n, 1]), int(PAIRS[n, 2]); H = np.array([[np.nan if x is None else x for x in r] for r in v['H']])
    for side, s_, q0 in (('A', i, 0), ('B', j, 2)):
        for t in (0, 1):
            meas = H[q0 + t, q0 + t] - MM[str(s_)]['E_meV'][t]
            rows.append((n, s_, t, meas) + feats(i, j, im, side, t) + (PAIRS[n, 3],))
R = np.array([r[3:] for r in rows]); T = np.array([r[2] for r in rows]); MOL = np.array([r[1] for r in rows]); NP = np.array([r[0] for r in rows])
for t in (0, 1):
    m = T == t; y = R[m, 0]; X = np.c_[R[m, 1], R[m, 2], np.ones(m.sum())]
    for name, cols in (('ES', [0, 2]), ('ES+IND', [0, 1, 2])):
        A = X[:, cols]; errs = []
        for q in range(len(y)):
            k = np.arange(len(y)) != q; c = np.linalg.lstsq(A[k], y[k], rcond=None)[0]; errs.append(y[q] - A[q] @ c)
        errs = np.array(errs); c = np.linalg.lstsq(A, y, rcond=None)[0]
        print(f'S{t+1} {name}: coef {np.round(c,2)} LOO median {np.median(np.abs(errs)):.0f} 90% {np.percentile(np.abs(errs),90):.0f} max {np.abs(errs).max():.0f}')
    worst = np.argsort(-np.abs(errs))[:6]
    print('   worst', [(int(NP[m][w]), int(MOL[m][w]), round(y[w]), round(R[m, 1][w]), round(R[m, 2][w]), round(errs[w])) for w in worst])
TW = FILM['tw']; ft = np.minimum(np.abs(TW), 180 - np.abs(TW)).max(axis=1)
print('--- untwisted molecules only (both end groups folded twist < 45 deg), fit on them ---')
for t in (0, 1):
    m = (T == t) & (ft[MOL] < 45); y = R[m, 0]; X = np.c_[R[m, 1], R[m, 2], np.ones(m.sum())]
    for name, cols in (('ES', [0, 2]), ('ES+IND', [0, 1, 2])):
        A = X[:, cols]; errs = []
        for q in range(len(y)):
            k = np.arange(len(y)) != q; c = np.linalg.lstsq(A[k], y[k], rcond=None)[0]; errs.append(y[q] - A[q] @ c)
        errs = np.array(errs); c = np.linalg.lstsq(A, y, rcond=None)[0]
        print(f'S{t+1} {name} n={m.sum()}: coef {np.round(c,2)} LOO median {np.median(np.abs(errs)):.0f} 90% {np.percentile(np.abs(errs),90):.0f} max {np.abs(errs).max():.0f}  (raw shift max {np.abs(y).max():.0f})')
    worst = np.argsort(-np.abs(errs))[:5]
    print('   worst', [(int(NP[m][w]), int(MOL[m][w]), round(ft[MOL[m][w]]), round(y[w]), round(errs[w]), round(R[m,4][w],2)) for w in worst])
