import numpy as np
from scipy.linalg import eigh
# 2x2 example from the review
Hh=np.diag([0.,40.]); H=np.array([[0,20.],[20,40.]]); E=Hh-H; eps=np.abs(E)
th,X=eigh(Hh); lt=eigh(H,eigvals_only=True); x=X[:,0]; b=abs(x)@eps@abs(x); rho=np.linalg.norm(eps@abs(x))
print('true lowest %.3f  first-order b %.3f  rho %.3f'%(lt[0],b,rho))
best=-1e9; tb=None
for t in np.linspace(0.05,3,5901):
    w=np.array([1,t]); r=(eps@w)/w; L=eigh(Hh-np.diag(r),eigvals_only=True)[0]
    if L>best: best,tb=L,t
print('upper bound (i): %.3f   lower bound (ii) best over w: %.3f at w2/w1=%.3f (sqrt2-1=%.3f)'%(th[0]+b,best,tb,np.sqrt(2)-1))
L2=max(eigh(Hh-np.diag((eps@np.array([1,t]))/np.array([1,t])),eigvals_only=True)[1] for t in (10,100,1000)); delta=L2-(th[0]+b)
print('certified lower bound on lambda_2: %.2f -> Kato-Temple window half-width b+rho^2/delta = %.3f'%(L2,b+rho**2/delta))
# random tests
rng=np.random.default_rng(1); fails=dict(i=0,ii=0,iii=0,iv=0); n_iv=0; T=4000
for trial in range(T):
    n=int(rng.integers(6,41)); H=rng.normal(size=(n,n)); H=(H+H.T)/2+np.diag(np.sort(rng.normal(0,3,n)))
    s=10**rng.uniform(-2,0); eps=np.abs(rng.normal(0,s,(n,n))); eps=(eps+eps.T)/2*(rng.random((n,n))<0.5); eps=np.maximum(eps,eps.T)
    E=eps*rng.uniform(-1,1,(n,n)); E=np.triu(E)+np.triu(E,1).T
    Hh=H+E; th,X=eigh(Hh); lt=eigh(H,eigvals_only=True); A=np.abs(X)
    w=rng.uniform(0.2,5,n); r=(eps@w)/w; Lo=eigh(Hh-np.diag(r),eigvals_only=True); Up=eigh(Hh+np.diag(r),eigvals_only=True)
    for k in range(min(n,5)):
        B=A[:,:k+1].T@eps@A[:,:k+1]; U=th[k]+np.linalg.norm(B,2)
        if k==0: U=min(U,th[0]+B[0,0])
        fails['i']+=lt[k]>U+1e-9; fails['ii']+=not(Lo[k]-1e-9<=lt[k]<=Up[k]+1e-9)
        rho=np.linalg.norm(eps@A[:,k]); fails['iii']+=np.min(np.abs(lt-th[k]))>rho+1e-9
        b=B[k,k]; a_=Up[k-1] if k>0 else -np.inf; be=Lo[k+1] if k+1<n else np.inf
        delta=min(th[k]-b-a_, be-th[k]-b)
        if delta>rho-b and delta>0:
            n_iv+=1; fails['iv']+=abs(lt[k]-th[k])>b+rho**2/delta+1e-9
print('random tests:',T,'matrices; failures',fails,'; gap-certified cases for (iv):',n_iv)
