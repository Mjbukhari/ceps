import pickle,numpy as np,json
from scipy.linalg import eigh
t=pickle.load(open('truth.pkl','rb')); D=pickle.load(open('desc.pkl','rb'))['F']; G=pickle.load(open('gauge.pkl','rb')); F=pickle.load(open('desc2.pkl','rb'))
J=G['Jg']; n=len(J); site=t['site']; P=np.array(t['P'])-1
S1=np.array([f['S_hh']*f['S_ll'] for f in D]); S2=np.array([f['S_hl']*f['S_lh'] for f in D])
models={'old (scaled Jc)':np.c_[[f['Jc'] for f in D]],'new':np.c_[F['JT'],F['dJ'],S1,S2]}
def H_of(Jv):
    H=np.diag(site.astype(float)); H[P[:,0],P[:,1]]=Jv; H[P[:,1],P[:,0]]=Jv; return H
wt=eigh(H_of(J),eigvals_only=True)
def fps(Z,k,seed):
    rng=np.random.default_rng(seed); sel=[int(rng.integers(n))]; d=np.linalg.norm(Z-Z[sel[0]],axis=1)
    while len(sel)<k:
        j=int(np.argmax(d)); sel.append(j); d=np.minimum(d,np.linalg.norm(Z-Z[j],axis=1))
    return sel
out={}
for name,X in models.items():
    Z=(X-X.mean(0))/X.std(0)
    for strat in ('random','fps'):
        for k in (12,24,50,100,200):
            r=[]
            for seed in range(20):
                tr=fps(Z,k,seed) if strat=='fps' else list(np.random.default_rng(seed).choice(n,k,replace=False))
                w=np.linalg.lstsq(X[tr],J[tr],rcond=None)[0]; Jh=X@w; Jh[tr]=J[tr]; e=np.abs(Jh-J); te=np.setdiff1d(np.arange(n),tr)
                wh=eigh(H_of(Jh),eigvals_only=True); de=np.abs(wh-wt)
                r.append((e[te].mean(),np.percentile(e[te],95),e[te].max(),de[:3].max(),de[:10].max(),de.mean(),de.max(),np.corrcoef(Jh[te],J[te])[0,1]))
            r=np.array(r); out[f'{name}|{strat}|{k}']=r.tolist()
            m=np.median(r,0)
            print('%-16s %-6s n=%3d | coupling MAE %.2f p95 %.1f max %.1f r %.4f | E1-3 max %.2f, E1-10 %.2f, all 800 mean %.2f max %.2f'%(name,strat,k,m[0],m[1],m[2],m[7],m[3],m[4],m[5],m[6]))
json.dump(out,open('lcurve2.json','w'))
