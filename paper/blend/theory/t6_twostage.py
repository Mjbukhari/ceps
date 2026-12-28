"""Two-stage CEPS on synthetic films: (1) exclusion stage: refine the site energies (cheap monomer calculations) of
every molecule whose LE diagonal can fall below the current target (H_ii - eps_ii < theta_1 + b_1), repeat until
stable; (2) pair stage: greedy batches of q pairs by eta_P. Counts vs film size."""
import numpy as np, scipy.sparse as sp, json, sys
from scipy.sparse.linalg import eigsh
sys.path.insert(0,'.'); from film_model import *
def lowest(A,k=2):
    w,X=eigsh(A,k=k,which='SA',tol=1e-9); o=np.argsort(w); return w[o],X[:,o]
out={}
for L in [7,9,11,13,15]:
  for seed in range(2):
    F=make_film(L,seed=500+10*L+seed); n=F['n']; r,c,v,blk=F['r'],F['c'],F['v'],F['blk']; N=F['N']
    rng=np.random.default_rng(seed)
    isdiag=r==c; isle=(r<F['nle'])&(c<F['nle']); isct=~isle
    cls=np.where(isdiag&(r<F['nle']),0,np.where(isdiag,1,np.where(isct,2,3)))
    scale=np.array([45.,110.,14.,6.])[cls]; err=rng.standard_t(3,size=len(v))*scale*0.7
    # the model misses the defects (like the crystal-trained model missed twisted molecules): defect site error = +|shift|
    site_mol=np.where(cls==0,r//2,-1); dmask=(cls==0)&np.isin(site_mol,np.where(F['defect'])[0])
    err=np.where(dmask,np.abs(err)+550.,err)
    vh=v+err; cap=np.array([np.abs(err[cls==k]).max() for k in range(4)])   # bars that hold (worst case)
    bid=blk-blk.min(); nb=bid.max()+1; fac=np.where(isdiag,1.,2.)
    site_known=np.zeros(N,bool); comp=np.zeros(nb,bool); eref=1.0
    def model():
        sk=(cls==0)&site_known[np.maximum(site_mol,0)]
        cm=comp[bid]|sk
        return np.where(cm,v,vh),np.where(cm,eref,cap[cls]),cm
    # stage 1: exclusion
    it=0
    while True:
        vt,bar,cm=model(); H=sym(n,r,c,vt); w,X=lowest(H); x=np.abs(X[:,0])
        b=np.sum(fac*bar*x[r]*x[c])
        dg=np.bincount(r[isdiag],weights=vt[isdiag],minlength=n); db=np.bincount(r[isdiag],weights=bar[isdiag],minlength=n)
        cand=np.where((dg[:F['nle']]-db[:F['nle']])<w[0]+b)[0]//2
        new=np.setdiff1d(np.unique(cand),np.where(site_known)[0])
        if len(new)==0 or it>30: break
        site_known[new]=True; it+=1
    n_mono=int(site_known.sum())
    # stage 2: greedy pairs
    q=4; hist=[]
    for t in range(25):
        vt,bar,cm=model(); H=sym(n,r,c,vt); w,X=lowest(H); x=np.abs(X[:,0]); W=fac*x[r]*x[c]
        b=np.sum(bar*W); hist.append(round(float(b),2))
        if b<10: break
        eta=np.bincount(bid,weights=np.where(cm,0,bar*W),minlength=nb); comp[np.argsort(-eta)[:q]]=True
    true_l=lowest(sym(n,r,c,v),1)[0][0]
    out[f'L{L}_s{seed}']=dict(N=N,pairs=int(nb),defects=int(F['defect'].sum()),monomers_stage1=n_mono,pairs_stage2=int(comp.sum()),b_history=hist,
                               theta=round(float(w[0]),1),true_lambda1=round(float(true_l),1))
    print(L,seed,out[f'L{L}_s{seed}'],flush=True)
json.dump(out,open('t6_twostage.json','w'),indent=1)
