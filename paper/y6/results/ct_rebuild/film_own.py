import numpy as np, sys, json, glob
from pyscf import gto
from scipy.spatial.distance import cdist
from scipy.special import erf
sys.path.insert(0,'/home/user/cheap'); import place as PL, film_channels as FC
H2MEV,A2B=FC.H2MEV,FC.A2B; Q0=FC.Q0; e1=FC.EPS; h=PL.H
D=np.load('/home/user/cheap/film4_feats.npz'); pairs=D['pairs']; imgs=D['imgs']
def own(s):
    d=np.load(f'/home/user/cheap/film_scf/scf_{s}.npz'); sym=list(d['sym']); X=d['X']
    mol=gto.M(atom=[(a,tuple(x)) for a,x in zip(sym,X)],basis='6-31g',verbose=0); S=mol.intor('int1e_ovlp'); lab=np.array([a for a,*_ in mol.ao_labels(fmt=False)])
    C=d['C']; tq=lambda p,q: np.bincount(lab,0.5*(C[:,p]*(S@C[:,q])+C[:,q]*(S@C[:,p])),mol.natm)
    o=[h-i for i in range(3)]; v=[h+1+i for i in range(3)]
    return X, np.array([[tq(p,q) for q in o] for p in o]), np.array([[tq(p,q) for q in v] for p in v])
def lam(xd,xa,EO,EV,QO,QV):
    r=cdist(xd,xa)*A2B; Kb=1/r; Ks=FC.ALPHA/r+FC.BETA*erf(FC.OMEGA*r)/r
    phiD=Kb@Q0*H2MEV; phiA=Kb.T@Q0*H2MEV
    Fo=np.diag(EO)-np.einsum('pqn,n->pq',QO,phiD); Fv=np.diag(EV)-np.einsum('pqn,n->pq',QV,phiA)
    W=np.einsum('ijm,mn,abn->ijab',QO,Ks,QV)*H2MEV; Hc=np.zeros((9,9))
    for x in range(9):
        i,a=divmod(x,3)
        for y in range(9):
            j,b=divmod(y,3); Hc[x,y]=(Fv[a,b] if i==j else 0)-(Fo[j,i] if a==b else 0)-W[i,j,a,b]
    return np.linalg.eigvalsh(.5*(Hc+Hc.T))[0]
if __name__=='__main__':
    have={int(f.split('_')[-1][:-4]) for f in glob.glob('/home/user/cheap/film_scf/scf_*.npz')}
    O={s:own(s) for s in have}
    EO=np.array([e1[h]-(e1[h]-e1[h-i]) for i in range(3)]); EV0=np.array([e1[h+1+i] for i in range(3)])
    out={}
    for n in range(len(pairs)):
        i,j,im=int(pairs[n,0]),int(pairs[n,1]),int(pairs[n,2])
        if i in O and j in O:
            xa=O[i][0]; xb=O[j][0]+imgs[im]
            out[n]=(lam(xa,xb,EO,EV0,O[i][1],O[j][2]), lam(xb,xa,EO,EV0,O[j][1],O[i][2]))   # (hole on i, hole on j); twist dL added in certify
    json.dump({str(k):v for k,v in out.items()},open('/home/user/cheap/film_own_lam.json','w'))
    print('molecules with own orbitals',len(O),'pairs recomputed',len(out))
