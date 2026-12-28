"""Test Theorem S1 (Combes-Thomas locality of the target eigenvector) and Theorem S2 (N-independent refinement count)."""
import numpy as np, scipy.sparse as sp, json, sys
from scipy.sparse.linalg import eigsh
from scipy.sparse.csgraph import shortest_path
sys.path.insert(0,'.'); from film_model import *
out={}
for L in [8,11,14,18,22]:
    F=make_film(L,seed=L)
    Hh=sym(F['n'],F['r'],F['c'],F['v'])
    w,X=eigsh(Hh,k=3,which='SA'); o=np.argsort(w); w=w[o]; X=X[:,o]
    x=X[:,0]; dlt=w[1]-w[0]
    A=abs(Hh).tocsr(); s=float((np.asarray(A.sum(1)).ravel()-abs(Hh.diagonal())).max())
    mu=np.log(1+dlt/(4*s))
    # graph distance on basis states: i~j if H_ij != 0 (this is the distance the theorem uses)
    G=(A>0).astype(float); c=int(np.argmax(abs(x)))
    dist=shortest_path(G,unweighted=True,indices=c)
    lhs=abs(x)*abs(x[c]); rhs=2*np.exp(-mu*dist)
    viol=int((lhs>rhs*(1+1e-9)).sum())
    # refinement count: pairs (blocks) ranked by eta_P with bars eps_bar on all elements, eps_ref after compute
    eps_bar={'site':80.,'J':15.,'ct':150.,'lect':30.}
    r,cc=F['r'],F['c']; isdiag=r==cc; isct=(r>=F['nle'])|(cc>=F['nle'])
    eb=np.where(isdiag&(r<F['nle']),80.,np.where(isdiag,150.,np.where(isct,30.,15.)))
    fac=np.where(isdiag,1.,2.); wt=abs(x[r])*abs(x[cc])*fac
    blocks=F['blk']; ub=np.unique(blocks)
    eta=np.bincount(blocks-blocks.min(),weights=eb*wt)
    b0=eta.sum(); srt=np.sort(eta)[::-1]; cum=np.cumsum(srt); res={}
    for eref in (0.05,0.01):
        for tau in (50.,20.,10.,5.,3.):
            ok=(b0-cum*(1-eref)<=tau)
            res[f'eref{eref}_tau{tau:g}']=int(np.argmax(ok))+1 if ok.any() else 'floor'
    out[L]=dict(N=F['N'],n=F['n'],blocks=len(ub),gap=round(float(dlt),1),s=round(s,1),mu=round(float(mu),4),maxamp=round(float(abs(x).max()),3),
               locality_violations=viol,b0=round(float(b0),1),m_tau=res)
    print(L,out[L],flush=True)
json.dump(out,open('t1_locality.json','w'),indent=1)
