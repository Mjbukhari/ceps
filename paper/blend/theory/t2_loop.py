"""Test Theorem K: one-round inequality of the implemented CEPS loop (first-order ranking, fixed batches q,
recalibration that may raise the bars of uncomputed elements)."""
import numpy as np, scipy.sparse as sp, json, sys
from scipy.sparse.linalg import eigsh
sys.path.insert(0,'.'); from film_model import *
def lowest2(A):
    w,X=eigsh(A,k=2,which='SA',tol=1e-10); o=np.argsort(w); return w[o],X[:,o]
rec=[]; fails=0; fails2=0; tot=0
for seed in range(6):
    F=make_film(9,seed=100+seed); n=F['n']; r,c,v,blk=F['r'],F['c'],F['v'],F['blk']
    rng=np.random.default_rng(seed)
    isdiag=r==c; isct=(r>=F['nle'])|(c>=F['nle'])
    cls=np.where(isdiag&(r<F['nle']),0,np.where(isdiag,1,np.where(isct,2,3)))     # site, CT energy, LE-CT, J
    scale=np.array([45.,110.,14.,6.])[cls]
    err=rng.standard_t(3,size=len(v))*scale*0.7                                   # heavy-tailed model errors
    vh=v+err
    bid=blk-blk.min(); nb=bid.max()+1
    # calibration set: 6 random blocks computed at start
    comp=np.zeros(nb,bool); comp[rng.choice(nb,6,replace=False)]=True
    eref=1.0
    cap=np.array([np.abs(err[(cls==k)&comp[bid]]).max() if ((cls==k)&comp[bid]).any() else 3*np.median(np.abs(err[cls==k])) for k in range(4)])
    q=8
    for t in range(10):
        cm=comp[bid]
        vt=np.where(cm,v,vh); bar=np.where(cm,eref,cap[cls])
        Ht=sym(n,r,c,vt); w,X=lowest2(Ht); x=X[:,0]; y=np.abs(x)
        fac=np.where(isdiag,1.,2.); W=y[r]*y[c]*fac
        bc=np.sum((bar*W)[cm]); bu=np.sum((bar*W)[~cm]); b=bc+bu
        eta=np.bincount(bid,weights=np.where(cm,0,bar*W),minlength=nb)
        B=np.argsort(-eta)[:q]; Sq=eta[B].sum(); M=int((eta>0).sum())
        newc=comp.copy(); newc[B]=True; inB=np.isin(bid,B)
        rr=np.max(eref/cap[cls][inB])
        # recalibration with errors seen on the newly computed blocks
        newcap=cap.copy()
        for k in range(4):
            m=(cls==k)&inB
            if m.any(): newcap[k]=max(cap[k],np.abs(err[m]).max())
        kap=float(np.max(newcap/cap))
        # drift: Delta on B elements bounded by (old bar + eref)
        Dbar=np.where(inB,newcap[cls]+eref,0.0)   # on the event that the recalibrated bars hold
        def mv(vals,vec): return sym(n,r,c,vals)@vec
        nu=np.linalg.norm(mv(Dbar,y))
        cm2=newc[bid]; vt2=np.where(cm2,v,vh); bar2=np.where(cm2,eref,newcap[cls])
        H2=sym(n,r,c,vt2); w2,X2=lowest2(H2); x2=X2[:,0]; y2=np.abs(x2)
        gam=w2[1]-w[0]
        W2=y2[r]*y2[c]*fac; b_next=np.sum(bar2*W2)
        Fm=sym(n,r,c,bar2*np.where(isdiag,1.,1.))   # F = fac*eps as a symmetric matrix: off-diagonal entries counted twice via symmetry
        drift=np.sqrt(2)*nu/gam*np.linalg.norm(Fm@(y+y2)) if gam>0 else np.inf
        sinT=np.sqrt(max(0.0,1-(x@x2)**2)); drift_post=np.sqrt(2)*sinT*np.linalg.norm(Fm@(y+y2))
        rhs=bc+rr*Sq+kap*(bu-Sq)+drift
        rhs_post=bc+rr*Sq+kap*(bu-Sq)+drift_post; ok2=b_next<=rhs_post*(1+1e-9); fails2+=(not ok2)
        ok=b_next<=rhs*(1+1e-9); fails+= (not ok); tot+=1
        rec.append(dict(seed=seed,t=t,b=round(b,2),b_next=round(b_next,2),rhs=round(rhs,2),kappa=round(kap,3),Sq_over_bu=round(Sq/bu,3) if bu>0 else None,q_over_M=round(q/M,4),drift=round(drift,2),drift_post=round(drift_post,3),rhs_post=round(rhs_post,2),ok=bool(ok),ok_post=bool(ok2)))
        comp=newc; cap=newcap
    print(seed,'done',flush=True)
json.dump(dict(fails=fails,fails_post=fails2,tested=tot,rounds=rec),open('t2_loop.json','w'),indent=1)
print('inequality failures (Davis-Kahan drift)',fails,'(exact drift)',fails2,'of',tot)
for d in rec[:12]: print(d)
