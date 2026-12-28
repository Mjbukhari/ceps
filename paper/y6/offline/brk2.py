from certify_mc import *
import scipy.sparse as sp, collections, sys
st=int(sys.argv[1]); lam=float(sys.argv[2]); half=300.
Hd = FM.build(FILM, mono, blocks_at(lam, half), S)
H, er, ec, ev, ecl, meas, ep = Hd["H"], Hd["er"], Hd["ec"], Hd["ev"], Hd["ecl"], Hd["meas"], Hd["ep"]
w, V = FM.lowest(H, 3); x = np.abs(V[:, st-1]); nle=Hd['nle']
site_meas = np.array([(c == "site energy") and ((r // 2) in mono) for c, r in zip(ecl, er)])
um = (~meas) | ((ecl == "site energy") & ~site_meas)
bar = np.where(um, [max(e, caps.get(c, e)) for e, c in zip(ev, ecl)], ev)
wt = x[er]*x[ec]*np.where(er==ec,1,2)
fo = bar*wt
d=collections.defaultdict(float); dm=collections.defaultdict(float)
for k in range(len(fo)): (d if um[k] else dm)[ecl[k]]+=fo[k]
print('state',st,'E',w[st-1],'first-order unmeasured',dict((k,round(v)) for k,v in d.items()),'measured',dict((k,round(v)) for k,v in dm.items()))
# weight by molecule / CT
mw = x[:nle:2]**2+x[1:nle:2]**2; top=np.argsort(-mw)[:8]; print('LE weight', [(int(m),round(mw[m],3), m in mono) for m in top])
cw = x[nle::2]**2+x[nle+1::2]**2; top=np.argsort(-cw)[:6]; print('CT weight', [(int(p),round(cw[p],3), str(p) in MC) for p in top])
idx=np.argsort(-fo)[:15]
for k in idx: print(round(fo[k],1), ecl[k], int(ep[k]), int(er[k]), int(ec[k]), bool(um[k]), round(bar[k]))
