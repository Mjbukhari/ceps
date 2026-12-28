import numpy as np, sys, json, scipy.sparse.linalg as spl
sys.path.insert(0,'/home/user/cheap'); import certify_v7 as C
D=np.load('film4_feats.npz'); tw=np.load('film4_twist.npy'); P=D['pairs']
Hd=C.build(D['F'],list(D['keys']),P,D['rms'],D['Cw'],D['imgs'],tw,None); nle=2*Hd['ns']; r,c,e=Hd['Erc']; cl=Hd['ecls']; fac=np.where(r==c,1.,2.)
def cert(H,mask,k,label):
    w,V=spl.eigsh(H,k=k,sigma=float(H.diagonal().min())-200,which='LM'); o=np.argsort(w); w,V=w[o],V[:,o]
    rr,cc,ee,cl_,ff=r[mask],c[mask],e[mask],cl[mask],fac[mask]; res=[]
    for s in range(k):
        x=np.abs(V[:,s]); con=ff*ee*x[rr]*x[cc]; br={kk:round(float(con[cl_==kk].sum())) for kk in set(cl_) if con[cl_==kk].sum()>5}
        ctw=(V[nle:,s]**2).sum() if V.shape[0]>nle else 0.0
        res.append((w[s],con.sum(),ctw,br)); print(f"{label} state {s+1}: {w[s]/1000:.3f} eV ± {con.sum():.0f} meV, CT weight {ctw:.2f}, {dict(sorted(br.items(),key=lambda t:-t[1]))}")
    return res
a=cert(Hd['H'],np.ones(len(r),bool),6,'full film')
b=cert(Hd['H'][:nle,:nle].tocsr(),(r<nle)&(c<nle),4,'excitons only')
json.dump(dict(full=[x[:3] for x in a],exc=[x[:3] for x in b]),open('final7.json','w'),default=float)
