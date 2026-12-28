import numpy as np, sys, json, time, scipy.sparse as sp, scipy.sparse.linalg as spl
sys.path.insert(0,'/home/user/cheap'); import os; os.chdir('/home/user/cheap'); import certify_v8 as C
D=np.load('film4_feats.npz'); tw=np.load('film4_twist.npy'); P=D['pairs']; A=json.load(open('adaptive_v8.json'))
out={}
def low(M,k,shift):
    w,V=spl.eigsh(M,k=k,sigma=shift,which='LM'); o=np.argsort(w); return w[o],V[:,o]
for row in [r for r in A if r['n_td'] in (0,3,5)]:
    t0=time.time(); C.TD=set(row['pairs']); Hd=C.build(D['F'],list(D['keys']),P,D['rms'],D['Cw'],D['imgs'],tw,None)
    H=Hd['H'].tocsr(); n=H.shape[0]; r,c,e=Hd['Erc']
    Eu=sp.coo_matrix((e,(r,c)),shape=(n,n)).tocsr(); Eps=(Eu+Eu.T-sp.diags(Eu.diagonal())).tocsr(); Eps.data=np.abs(Eps.data)
    s0=float(H.diagonal().min())-300
    th,X=low(H,8,s0); K=6
    ax=np.abs(X[:,:K]); B=ax.T@(Eps@ax)            # B_ab = |x_a|^T eps |x_b|
    b=np.diag(B).copy(); rho=np.linalg.norm(Eps@ax,axis=0)
    U=[th[k]+np.linalg.norm(B[:k+1,:k+1],2) for k in range(K)]; U[0]=th[0]+b[0]
    R=np.asarray(Eps.sum(1)).ravel()
    lo,_=low(H-sp.diags(R),K,s0-2000); hi,_=low(H+sp.diags(R),K,s0)
    # scaled variant: w = |x_1| + tau (tighter where state 1 lives)
    best=lo.copy()
    for tau in (1e-1,3e-2,1e-2,3e-3):
        w=np.abs(X[:,0])+tau*np.abs(X[:,0]).max(); Rw=(Eps@w)/w
        lw,_=low(H-sp.diags(Rw),K,s0-3000); best=np.maximum(best,lw)
    ctw=[float(np.sum(X[2*Hd['ns']:,k]**2)) for k in range(K)]
    out[row['n_td']]=dict(theta=th[:K].tolist(),b=b.tolist(),rho=rho.tolist(),U=U,L_rows=lo.tolist(),L_best=best.tolist(),U_rows=hi.tolist(),
        B=B.tolist(),ct=ctw,Rmax=float(R.max()),Rmed=float(np.median(R)),eps_norm=float(spl.eigsh(Eps,k=1,which='LA',return_eigenvectors=False)[0]))
    o=out[row['n_td']]; print(row['n_td'],'pairs  %.0fs'%(time.time()-t0))
    for k in range(K): print(' st%d th %.4f b %.0f rho %.0f | U %.4f  L_rows %.4f L_best %.4f  ct %.2f'%(k+1,th[k]/1e3,b[k],rho[k],U[k]/1e3,lo[k]/1e3,best[k]/1e3,ctw[k]))
    print(' R max %.0f median %.0f, ||eps||2 %.0f'%(o['Rmax'],o['Rmed'],o['eps_norm']))
json.dump(out,open('/home/user/rig/y6_rig.json','w'))
