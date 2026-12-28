import numpy as np, sys, json, scipy.sparse as sp, scipy.sparse.linalg as spl
sys.path.insert(0,'/home/user/cheap'); import certify_v6 as C
D=np.load('film4_feats.npz'); tw=np.load('film4_twist.npy'); P=D['pairs']; A=json.load(open('adaptive.json'))
for row in (A[0],A[5]):
    C.TD=set(row['pairs']); Hd=C.build(D['F'],list(D['keys']),P,D['rms'],D['Cw'],D['imgs'],tw,None)
    H=Hd['H']; w,V=spl.eigsh(H,k=6,sigma=float(H.diagonal().min())-200,which='LM'); o=np.argsort(w); w,V=w[o],V[:,o]
    r,c,e=Hd['Erc']; n=H.shape[0]; E=sp.coo_matrix((e,(r,c)),shape=(n,n)).tocsr(); Es=E+E.T-sp.diags(E.diagonal())
    fac=np.where(r==c,1.0,2.0)
    for s in range(6):
        x=np.abs(V[:,s]); first=np.sum(fac*e*x[r]*x[c]); resid=np.linalg.norm(Es@x)
        print(f"{row['n_td']} extra pairs, state {s+1} {w[s]/1000:.3f} eV: first-order bound {first:.0f}, rigorous residual bound {resid:.0f} meV")
