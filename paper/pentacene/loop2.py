import pickle,numpy as np,json,sys,time
from scipy.linalg import eigh
t=pickle.load(open('truth.pkl','rb')); D=pickle.load(open('desc.pkl','rb'))['F']; G=pickle.load(open('gauge.pkl','rb')); F=pickle.load(open('desc2.pkl','rb'))
J=G['Jg']; site=t['site']; P=np.array(t['P'])-1; n=len(J); K=3
ntr=int(sys.argv[1]); seed=int(sys.argv[2]); STEPS=int(sys.argv[3]); out=sys.argv[4]
S1=np.array([f['S_hh']*f['S_ll'] for f in D]); S2=np.array([f['S_hl']*f['S_lh'] for f in D])
X=np.c_[F['JT'],F['dJ'],S1,S2]; Z=(X-X.mean(0))/X.std(0)
da=np.array([f['d_atom'] for f in D]); dc=np.array([f['d_com'] for f in D])
rng=np.random.default_rng(seed); sel=[int(rng.integers(n))]; d=np.linalg.norm(Z-Z[sel[0]],axis=1)
while len(sel)<ntr:
    j=int(np.argmax(d)); sel.append(j); d=np.minimum(d,np.linalg.norm(Z-Z[j],axis=1))
TR=sel; w=np.linalg.lstsq(X[TR],J[TR],rcond=None)[0]; Jhat=X@w
l=[X[q]@np.linalg.lstsq(X[[x for x in TR if x!=q]],J[[x for x in TR if x!=q]],rcond=None)[0]-J[q] for q in TR]
eps=float(np.max(np.abs(l)))
def H_of(Jv):
    H=np.diag(site.astype(float)); H[P[:,0],P[:,1]]=Jv; H[P[:,1],P[:,0]]=Jv; return H
wt=eigh(H_of(J),eigvals_only=True,subset_by_index=[0,K-1]); others=np.setdiff1d(np.arange(n),TR); err=np.abs(Jhat-J)
res=dict(ntr=ntr,seed=seed,coef=w.tolist(),eps=eps,test_mae=float(err[others].mean()),inside=float(np.mean(err[others]<=eps)),true=wt.tolist())
def cert(known):
    Jv=np.where(known,J,Jhat); w_,V=eigh(H_of(Jv),subset_by_index=[0,K-1])
    eta=2*np.abs(V[P[:,0]])*np.abs(V[P[:,1]])*eps; eta[known]=0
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
res['cert']=loop(lambda eta,known: int(np.argmax(eta.max(1))))
res['atom']=loop(static(others[np.argsort(da[others])]))
res['com']=loop(static(others[np.argsort(dc[others])]))
res['random']=[loop(static(rng.permutation(others))) for _ in range(3)]
json.dump(res,open(out,'w'))
c=res['cert']; allL=[res['cert'],res['atom'],res['com']]+res['random']
viol=sum(any(e>b+1e-9 for e,b in zip(*s)) for L_ in allL for s in L_)
f1=next((i for i,s in enumerate(c) if max(s[0])<1),None); f05=next((i for i,s in enumerate(c) if max(s[0])<0.5),None)
print('ntr %d seed %d eps %.1f test MAE %.2f inside %.3f | viol %d/%d | n=0 err %.2f bound %.1f | cert <1 meV at %s, <0.5 at %s | n=20 %.2f n=40 %.2f | atom@100 %.2f com@100 %.2f'%(ntr,seed,eps,res['test_mae'],res['inside'],viol,sum(len(L_) for L_ in allL),max(c[0][0]),max(c[0][1]),f1,f05,max(c[20][0]),max(c[40][0]),max(res['atom'][100][0]),max(res['com'][100][0])))
