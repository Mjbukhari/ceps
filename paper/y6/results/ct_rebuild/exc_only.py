import numpy as np, sys, json, scipy.sparse as sp, scipy.sparse.linalg as spl
sys.path.insert(0,'/home/user/cheap'); import certify_v5 as C
D=np.load('film4_feats.npz'); tw=np.load('film4_twist.npy')
Hd=C.build(D['F'],list(D['keys']),D['pairs'],D['rms'],D['Cw'],D['imgs'],tw,None); nle=2*Hd['ns']
H=Hd['H'][:nle,:nle].tocsr(); r,c,e=Hd['Erc']; cl=Hd['ecls']; m=(r<nle)&(c<nle); r,c,e,cl=r[m],c[m],e[m],cl[m]
w,V=spl.eigsh(H,k=6,sigma=float(H.diagonal().min())-200,which='LM'); o=np.argsort(w); w,V=w[o],V[:,o]
fac=np.where(r==c,1.0,2.0); res=[]
for s in range(6):
    x=np.abs(V[:,s]); con=fac*e*x[r]*x[c]; b=con.sum(); br={k:round(float(con[cl==k].sum())) for k in sorted(set(cl)) if con[cl==k].sum()>1}
    pr=1/np.sum(V[:,s]**4); res.append(dict(E=w[s],bound=b,breakdown=br,n_mol=pr/2))
    print(f"exciton-only state {s+1}: {w[s]/1000:.3f} eV  bound +/- {b:.0f} meV  over ~{pr/2:.1f} molecules  {br}")
json.dump(res,open('exc_only.json','w'),indent=1)
