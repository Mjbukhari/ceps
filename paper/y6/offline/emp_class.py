from rank_pairs import *
import pickle
CL = pickle.load(open('class.pkl', 'rb')); floor, pc = CL['floor'], CL['pair_class']
print('class-0 floors', {k: round(v) for k, v in floor.items() if k[1] == 0})
for st, lam in ((2, 1600.0), (3, 1649.0)):
    Hd, w, V = setup(lam, 60.0); x = np.abs(V[:, st - 1])
    er, ec, ev, ecl, meas, ep = Hd["er"], Hd["ec"], Hd["ev"], Hd["ecl"], Hd["meas"], Hd["ep"]
    site_meas = np.array([(c == "site energy") and ((r // 2) in mono) for c, r in zip(ecl, er)])
    um = (~meas) | ((ecl == "site energy") & ~site_meas)
    def capof(e, c, p):
        if p >= 0 and (c, int(pc[p])) in floor: return max(e, floor[(c, int(pc[p]))]) if False else floor[(c, int(pc[p]))]
        return caps.get(c, e)
    bar = np.where(um, [capof(e, c, p) for e, c, p in zip(ev, ecl, ep)], ev)
    Es = sp.coo_matrix((bar, (er, ec)), shape=Hd['H'].shape).tocsr(); Es = (Es + Es.T - sp.diags(Es.diagonal())).tocsr()
    wt = x[er] * x[ec]; fo = np.sum(np.where(er == ec, 1, 2) * bar * wt)
    nbr = np.isin(ep, rank_pairs_order := json.load(open('rank_pairs.json'))[str(st)]['order'][:13 if st == 2 else 7])
    print(f'state {st}: E {w[st-1]:.0f}  empirical class caps -> window {np.linalg.norm(Es @ x):.0f} first-order {fo:.0f};  classes of its key pairs', sorted(set(int(pc[p]) for p in json.load(open("rank_pairs.json"))[str(st)]["order"][:7])))
