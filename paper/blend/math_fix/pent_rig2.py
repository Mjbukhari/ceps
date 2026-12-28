import numpy as np, re, pickle, json, sys
from scipy.linalg import eigh
rows=[l.rstrip('\n').split('\t') for l in open('/mnt/project-files/pentacene-data/EET_Data.txt')][1:]
P=[];J=[];w={}
for r in rows:
    k,a,b=map(int,re.match(r'Dimer(\d+)_M(\d+)_M(\d+)',r[1]).groups()); v=[float(x) for x in r[2:10]]
    for mi,val in ((a,v[5]-v[0]/2),(b,v[5]+v[0]/2)): w.setdefault(mi,[]).append(val)
    P.append((a-1,b-1)); J.append(v[7])
N=max(w); site=np.array([np.mean(w[i]) for i in range(1,N+1)]); P=np.array(P); J=np.array(J)
Z=np.load('/home/user/ncs/pent_parity.npz'); Jg=Z['Jg']; assert np.allclose(np.abs(Jg),np.abs(J))
F=pickle.load(open('/mnt/project-files/pentacene-test/desc2.pkl','rb')); X=np.c_[F['JT'],F['dJ']]; Zs=(X-X.mean(0))/X.std(0)
n=len(J); K=3
def Hof(Jv): H=np.diag(site.astype(float)); H[P[:,0],P[:,1]]=Jv; H[P[:,1],P[:,0]]=Jv; return H
lt=eigh(Hof(Jg),eigvals_only=True,subset_by_index=[0,K-1])
def low(M): return eigh(M,eigvals_only=True,subset_by_index=[0,K-1])
stats=dict(tests=0,inside=0,inside_first=0,valid_steps=0,steps=0,width_rig=[],width_first=[],err=[],kt=0,kt_inside=0,width_kt=[],step=[],order=[])
for seed in range(5):
    rng=np.random.default_rng(seed); sel=[int(rng.integers(n))]; d=np.linalg.norm(Zs-Zs[sel[0]],axis=1)
    while len(sel)<12: j=int(np.argmax(d)); sel.append(j); d=np.minimum(d,np.linalg.norm(Zs-Zs[j],axis=1))
    TR=sel; c=np.linalg.lstsq(X[TR],Jg[TR],rcond=None)[0]; Jh=X@c
    eps=max(abs(X[q]@np.linalg.lstsq(X[[t for t in TR if t!=q]],Jg[[t for t in TR if t!=q]],rcond=None)[0]-Jg[q]) for q in TR)
    others=np.setdiff1d(np.arange(n),TR); mae=np.abs(Jh-Jg)[others].mean(); inb=np.mean(np.abs(Jh-Jg)[others]<=eps)
    print('seed',seed,'eps %.2f mae %.3f inside bars %.4f'%(eps,mae,inb),flush=True)
    def run(order_fn,steps=100,tag='cert'):
        known=np.zeros(n,bool); known[TR]=True
        for s in range(steps+1):
            Jv=np.where(known,Jg,Jh); Hh=Hof(Jv); th,V=eigh(Hh,subset_by_index=[0,K-1])
            e=np.where(known,0.0,eps); ax=np.abs(V)
            Eps=np.zeros((N,N)); Eps[P[:,0],P[:,1]]=e; Eps[P[:,1],P[:,0]]=e
            B=ax.T@Eps@ax; b=np.diag(B); R=Eps.sum(1)
            U=np.array([th[k]+np.linalg.norm(B[:k+1,:k+1],2) for k in range(K)]); U[0]=th[0]+b[0]
            U=np.minimum(U,low(Hh+np.diag(R))); L4=eigh(Hh-np.diag(R),eigvals_only=True,subset_by_index=[0,K]); L=L4[:K]; Lk1=L4[K]
            valid=bool(np.all(np.abs(Jv-Jg)<=e+1e-9)); stats['steps']+=1; stats['valid_steps']+=valid
            for k in range(K):
                stats['tests']+=1; ok=L[k]-1e-9<=lt[k]<=U[k]+1e-9; stats['inside']+=ok
                stats['inside_first']+=abs(th[k]-lt[k])<=b[k]+1e-9
                stats['width_rig'].append(max(U[k]-th[k],th[k]-L[k])); stats['width_first'].append(b[k]); stats['err'].append(abs(th[k]-lt[k]))
                if not ok: print('  outside: seed',seed,'step',s,'state',k,'valid bars',valid)
                rho=np.linalg.norm(Eps@ax[:,k]); a_=U[k-1] if k>0 else -np.inf; be=L[k+1] if k+1<K else Lk1
                delta=min(th[k]-b[k]-a_, be-th[k]-b[k]); stats['step'].append(s); stats['order'].append(tag)
                if delta>0 and rho<b[k]+delta:
                    wkt=b[k]+rho**2/delta; stats['kt']+=1; stats['kt_inside']+=abs(th[k]-lt[k])<=wkt+1e-9; stats['width_kt'].append(min(wkt,max(U[k]-th[k],th[k]-L[k])))
                else: stats['width_kt'].append(max(U[k]-th[k],th[k]-L[k]))
            if s==steps: break
            eta=2*np.abs(V[P[:,0]])*np.abs(V[P[:,1]])*e[:,None]
            known[order_fn(eta,known)]=True
    run(lambda eta,known:int(np.argmax(eta.max(1))))
    for r_ in range(3):
        it=iter(rng.permutation(others)); run(lambda eta,known,it=it: next(q for q in it if not known[q]),tag='random')
s=stats; print('tests',s['tests'],'rigorous inside',s['inside'],'first-order inside',s['inside_first'],'steps with all bars valid',s['valid_steps'],'/',s['steps'])
wr=np.array(s['width_rig']); wf=np.array(s['width_first']); er=np.array(s['err'])
print('median ratio rigorous/first %.2f, median ratio rigorous/true %.1f'%(np.median(wr/wf),np.median(wr/np.maximum(er,1e-6))))
print('Kato-Temple gap certified in',s['kt'],'tests, inside',s['kt_inside']); wk=np.array(s['width_kt']); st=np.array(s['step']); od=np.array(s['order'])
for n_ in (0,3,20,40,100):
    m=(st==n_)&(od=='cert'); print('cert step',n_,'median first %.2f  rigorous %.2f  KT-sharpened %.2f  true %.3f'%(np.median(wf[m]),np.median(wr[m]),np.median(wk[m]),np.median(er[m])))
print('overall median sharpened/first %.2f'%np.median(wk/wf))
json.dump({k:(int(v) if not isinstance(v,list) else [str(x) if isinstance(x,str) else float(x) for x in v]) for k,v in s.items()},open('pent_rig.json','w'))
