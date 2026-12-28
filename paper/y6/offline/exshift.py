"""Neighbour shift of a molecule's S1/S2 from its own TDDFT excitation charges in the neighbour's ground-state charges."""
from certify_mc import *
import json
from scipy.spatial.distance import cdist
FMJ = json.load(open('/home/user/y6unity/inputs/film_mols.json'))
XYZ = {int(k): np.array(v) for k, v in FMJ['xyz'].items()}
G = np.load('gfn2_film4.npz')['charges']
A2B = 1 / 0.529177210903; H2 = 27211.386245988
PAIRS = FILM['pairs']; IM = FILM['imgs']
def es_shift(i, j, im, side, t, qsrc='tddft'):
    xi = XYZ[i]; xj = XYZ[j] + IM[im]
    if side == 'B': i, j, xi, xj = j, i, xj, xi
    dq = np.array(MM[str(i)]['excitation_charge_change'][t])
    qj = np.array(MM[str(j)]['lowdin_charges']) if (qsrc == 'tddft' and str(j) in MM) else G[j]
    r = cdist(xi, xj) * A2B
    return float(dq @ (1 / r) @ qj) * H2
if __name__ == '__main__':
    rows = []
    for k, v in MC.items():
        n = int(k); i, j, im = int(PAIRS[n, 0]), int(PAIRS[n, 1]), int(PAIRS[n, 2]); H = np.array([[np.nan if x is None else x for x in r] for r in v['H']])
        for side, s_, q0 in (('A', i, 0), ('B', j, 2)):
            for t in (0, 1):
                meas = H[q0 + t, q0 + t] - MM[str(s_)]['E_meV'][t]
                rows.append((n, s_, t, meas, es_shift(i, j, im, side, t, 'tddft'), es_shift(i, j, im, side, t, 'gfn2'), PAIRS[n, 3]))
    R = np.array([r[3:] for r in rows]); T = np.array([r[2] for r in rows])
    for t in (0, 1):
        m = T == t; y, xe, xg, d = R[m, 0], R[m, 1], R[m, 2], R[m, 3]
        print(f'S{t+1}: measured shift median |.| {np.median(np.abs(y)):.0f}, max {np.abs(y).max():.0f};  corr ES(tddft) {np.corrcoef(y,xe)[0,1]:.2f}, ES(gfn2) {np.corrcoef(y,xg)[0,1]:.2f}')
        for name, x in (('tddft q', xe), ('gfn2 q', xg)):
            errs = []
            for q in range(len(y)):
                k = np.arange(len(y)) != q; A = np.c_[x[k], np.ones(k.sum())]; c = np.linalg.lstsq(A, y[k], rcond=None)[0]
                errs.append(y[q] - (c[0] * x[q] + c[1]))
            errs = np.abs(errs); c = np.linalg.lstsq(np.c_[x, np.ones(len(x))], y, rcond=None)[0]
            print(f'   {name}: fit scale {c[0]:.2f} const {c[1]:.1f}; LOO error median {np.median(errs):.0f} 90% {np.percentile(errs,90):.0f} max {errs.max():.0f}')
    json.dump([list(map(float, r[3:])) + [int(r[0]), int(r[1]), int(r[2])] for r in rows], open('exshift_rows.json', 'w'))
