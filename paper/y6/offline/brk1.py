from certify_mc import *
import scipy.sparse as sp
lam, half = 1495.0, 82.0
Hd = FM.build(FILM, mono, blocks_at(lam, half), S)
H, er, ec, ev, ecl, meas = Hd["H"], Hd["er"], Hd["ec"], Hd["ev"], Hd["ecl"], Hd["meas"]
w, V = FM.lowest(H, 3)
x = np.abs(V[:, 0]); bar = ev.copy()
um = (~meas)
bar = np.where(um, [max(e, caps.get(c, e)) for e, c in zip(ev, ecl)], ev)
Es = sp.coo_matrix((bar, (er, ec)), shape=H.shape).tocsr(); Es = (Es + Es.T - sp.diags(Es.diagonal())).tocsr()
r = Es @ x; print('eta', np.linalg.norm(r))
top = np.argsort(-np.abs(r))[:8]
for t in top:
    mol = t // 2 if t < Hd['nle'] else None
    print('row', t, 'mol/LE' if mol is not None else 'CT pair %d' % ((t - Hd['nle']) // 2), mol, 'x', round(x[t], 3), 'resid', round(r[t], 1))
# per element contributions to row with largest residual
for t in top[:3]:
    q = np.where((er == t) | (ec == t))[0]
    con = [(round(bar[k] * x[ec[k] if er[k] == t else er[k]], 1), ecl[k], int(Hd['ep'][k]), bool(meas[k]), round(bar[k], 1)) for k in q]
    con.sort(key=lambda z: -z[0]); print(t, con[:10])
