"""Rank unmeasured film pairs by how much measuring them narrows states 2 and 3; project windows."""
from certify_mc import *
import scipy.sparse as sp, json
def setup(lam, half):
    Hd = FM.build(FILM, mono, blocks_at(lam, half), S)
    w, V = FM.lowest(Hd['H'], 3)
    return Hd, w, V
def window(Hd, x, extra_meas=(), new_bar=2.0):
    er, ec, ev, ecl, meas, ep = Hd["er"], Hd["ec"], Hd["ev"], Hd["ecl"], Hd["meas"], Hd["ep"]
    site_meas = np.array([(c == "site energy") and ((r // 2) in mono) for c, r in zip(ecl, er)])
    um = (~meas) | ((ecl == "site energy") & ~site_meas)
    bar = np.where(um, [max(e, caps.get(c, e)) for e, c in zip(ev, ecl)], ev)
    if len(extra_meas):
        m = np.isin(ep, list(extra_meas)) & um; bar = np.where(m, new_bar, bar); um = um & ~m
    Es = sp.coo_matrix((bar, (er, ec)), shape=Hd['H'].shape).tocsr(); Es = (Es + Es.T - sp.diags(Es.diagonal())).tocsr()
    wt = x[er] * x[ec]
    fo = float(np.sum(np.where(er == ec, 1, 2) * bar * wt))
    return float(np.linalg.norm(Es @ x)), fo, bar, um, wt
if __name__ == '__main__':
    res = {}
    for st, lam in ((2, 1600.0), (3, 1649.0)):
        Hd, w, V = setup(lam, 60.0)
        x = np.abs(V[:, st - 1])
        eta0, fo0, bar, um, wt = window(Hd, x)
        contrib = {}
        for k in np.where(um & (Hd['ep'] >= 0))[0]:
            p = int(Hd['ep'][k]); contrib[p] = contrib.get(p, 0) + bar[k] * wt[k] * (1 if Hd['er'][k] == Hd['ec'][k] else 2)
        order = sorted(contrib, key=lambda p: -contrib[p])[:30]
        print(f'state {st}: E {w[st-1]:.0f} now window {eta0:.0f} first-order {fo0:.0f}')
        cum = []
        for n in range(0, 26):
            eta, fo, *_ = window(Hd, x, order[:n]); cum.append((n, round(eta), round(fo)))
        print('  add pairs in order:', [(p, round(contrib[p])) for p in order[:26]])
        print('  window after n pairs:', cum)
        res[st] = dict(order=order, contrib={p: contrib[p] for p in order}, cum=cum, E=float(w[st - 1]))
    json.dump(res, open('rank_pairs.json', 'w'), indent=1)
