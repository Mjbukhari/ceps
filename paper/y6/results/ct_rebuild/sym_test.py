import numpy as np, json, sys
from networkx.algorithms import isomorphism as iso
from scipy.spatial.distance import cdist
from scipy.special import erf
sys.path.insert(0,'/home/user/cheap'); import calib, place as PL, film_channels as FC
from mapping import g, rmsd, map_to_ref
S0,X0=calib.S0,calib.X0; G=g(S0,X0); auts=[]
for m in iso.GraphMatcher(G,G,node_match=lambda a,b:a['e']==b['e']).isomorphisms_iter():
    p=np.array([m[i] for i in range(len(S0))]); auts.append((rmsd(X0,X0[p],reflect=True),(p!=np.arange(len(p))).sum(),p))
print('automorphisms',len(auts),sorted([(round(a,2),b) for a,b,_ in auts])[:6])
SW=[p for a,b,p in sorted(auts,key=lambda t:(-t[1]))][0]    # the one that moves the most atoms (end swap)
np.save('/home/user/cheap/ref_swap_perm.npy',SW)
RC=FC.RC; Q0,QH,QL=RC['q0'],RC['qh'],RC['ql']; H2MEV,A2B=FC.H2MEV,FC.A2B
def placed_both(m):
    S,X=calib.heavy(m); r,p=map_to_ref(S0,X0,S,X); Xm=X[p]
    return [np.array([x for _,x in PL.place(Xm)[0]]), np.array([x for _,x in PL.place(Xm[SW])[0]])]   # Xm[SW]: other end-assignment
P=calib.P; blk=json.load(open('/mnt/project-files/y6-results/diab/diab_blocks.json')); rows=[]
for c in sorted(blk):
    b=blk[c]; pr=P['pairs'][c]; Hb=np.array(b['H']); ix={n:i for i,n in enumerate(b['kept'])}
    XA,XB=placed_both(int(pr['mol_a'])),placed_both(int(pr['mol_b']))
    for nm in ('CT_A->B','CT_B->A'):
        if nm not in ix: continue
        md,ma=(pr['mol_a'],pr['mol_b']) if nm=='CT_A->B' else (pr['mol_b'],pr['mol_a']); XD,XAc=(XA,XB) if nm=='CT_A->B' else (XB,XA)
        ed=np.load(f"/mnt/project-files/y6-results/mono/mol_0000{calib.base(int(md))}.npz")['mo_energy']*H2MEV
        ea=np.load(f"/mnt/project-files/y6-results/mono/mol_0000{calib.base(int(ma))}.npz")['mo_energy']*H2MEV
        h=PL.H; eo=np.array([ed[h-i] for i in range(3)]); ev=np.array([ea[h+1+a] for a in range(3)])
        vals=[]
        for xd in XD:
            for xa in XAc:
                r=cdist(xd,xa)*A2B; Kb=1/r; Ks=FC.ALPHA/r+FC.BETA*erf(FC.OMEGA*r)/r
                base=ev[0]-eo[0]+(QH@(Kb@Q0))*H2MEV-(QL@(Kb.T@Q0))*H2MEV-(QH@Ks@QL)*H2MEV
                d,_=FC.delta(xd,xa,eo,ev); vals.append((base,base+d))
        vals=np.array(vals); rows.append(dict(pair=c,ct=nm,tddft=Hb[ix[nm],ix[nm]],base0=vals[0,0],ch0=vals[0,1],base_sym=vals[:,0].mean(),ch_sym=vals[:,1].mean(),ch_spread=np.ptp(vals[:,1])))
        r_=rows[-1]; print(f"{c} {nm}: TDDFT {r_['tddft']:.0f}  channel (one mapping) {r_['ch0']:.0f}  channel (symmetrized) {r_['ch_sym']:.0f}  spread over end assignments {r_['ch_spread']:.0f}",flush=True)
json.dump(rows,open('/home/user/cheap/sym_test.json','w'),indent=1)
y=np.array([r['tddft'] for r in rows]); pc=[r['pair'] for r in rows]
for key in ('base0','base_sym','ch0','ch_sym'):
    x=np.array([r[key] for r in rows]); e=[]
    for k in range(len(y)):
        m=np.array([p!=pc[k] for p in pc]); e.append(y[k]-x[k]-np.mean(y[m]-x[m]))
    e=np.array(e); print(f'{key}: offset {np.mean(y-x):.0f}, leave-one-pair-out rms {np.sqrt(np.mean(e**2)):.0f}, max {np.abs(e).max():.0f} meV')
