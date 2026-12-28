import pickle,numpy as np,json,sys,time
from scipy.linalg import eigh
t=pickle.load(open('truth.pkl','rb')); D=pickle.load(open('desc.pkl','rb'))['F']; G=pickle.load(open('gauge.pkl','rb'))
J=G['Jg']; site=t['site']; N=len(site); P=np.array(t['P'])-1; n=len(J); K=3
kind=sys.argv[1]; ntr=int(sys.argv[2]); seed=int(sys.argv[3]); STEPS=int(sys.argv[4]); out=sys.argv[5]
jc=np.array([f['Jc'] for f in D]); da=np.array([f['d_atom'] for f in D]); dc=np.array([f['d_com'] for f in D])
Xm=np.c_[jc] if kind=='jc' else np.c_[np.ones(n),jc,[f['S_hh']*f['S_ll'] for f in D],[f['S_hl']*f['S_lh'] for f in D]]
rng=np.random.default_rng(seed); TR=list(rng.choice(n,ntr,replace=False))
w=np.linalg.lstsq(Xm[TR],J[TR],rcond=None)[0]; Jhat=Xm@w
l=[]
for q in TR:
    r=[x for x in TR if x!=q]; ww=np.linalg.lstsq(Xm[r],J[r],rcond=None)[0]; l.append(Xm[q]@ww-J[q])
eps=float(np.max(np.abs(l)))
def H_of(Jv):
    H=np.diag(site.astype(float)); H[P[:,0],P[:,1]]=Jv; H[P[:,1],P[:,0]]=Jv; return H
wt=eigh(H_of(J),eigvals_only=True,subset_by_index=[0,K-1])
others=np.setdiff1d(np.arange(n),TR); err=np.abs(Jhat-J)
res=dict(kind=kind,ntr=ntr,seed=seed,coef=w.tolist(),eps=eps,loo_mae=float(np.mean(np.abs(l))),
         test_mae=float(err[others].mean()),test_max=float(err[others].max()),inside=float(np.mean(err[others]<=eps)),true=wt.tolist())
def cert(known):
    Jv=np.where(known,J,Jhat); w_,V=eigh(H_of(Jv),subset_by_index=[0,K-1])
    eta=2*np.abs(V[P[:,0]])*np.abs(V[P[:,1]])*eps   # (n,K)
    eta[known]=0
    return np.abs(w_-wt), eta.sum(0), eta
def loop(order_fn):
    known=np.zeros(n,bool); known[TR]=True; o=[]
    for s in range(STEPS+1):
        e,b,eta=cert(known); o.append((e.tolist(),b.tolist()))
        if s==STEPS: break
        known[order_fn(eta,known)]=True
    return o
def static(order):
    it=iter(order); return lambda eta,known: next(q for q in it if not known[q])
t0=time.time()
res['cert']=loop(lambda eta,known: int(np.argmax(eta.max(1))))
res['atom']=loop(static(others[np.argsort(da[others])]))
res['com']=loop(static(others[np.argsort(dc[others])]))
res['random']=[loop(static(rng.permutation(others))) for _ in range(5)]
json.dump(res,open(out,'w'))
c=res['cert']; viol=sum(any(e>b+1e-9 for e,b in zip(*s)) for s in c)
vall=sum(any(e>b+1e-9 for e,b in zip(*s)) for L_ in [res['cert'],res['atom'],res['com']]+res['random'] for s in L_)
print(kind,ntr,seed,'coef',np.round(w,3),'eps %.1f LOO MAE %.2f test MAE %.2f max %.1f inside %.3f'%(eps,res['loo_mae'],res['test_mae'],res['test_max'],res['inside']),'| viol cert %d/%d all %d/%d'%(viol,len(c),vall,len(c)*8),'%.0fs'%(time.time()-t0))
for s in (0,5,10,20,40,80,160,STEPS):
    if s<=STEPS:
        f=lambda L_: (max(L_[s][0]),max(L_[s][1]))
        rr=np.mean([max(r[s][0]) for r in res['random']])
        print(' n=%3d cert err %.2f bound %.1f | atom err %.2f bound %.1f | com err %.2f | random err %.2f'%(s,*f(c),*f(res['atom']),max(res['com'][s][0]),rr))
