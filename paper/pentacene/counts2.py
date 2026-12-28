import pickle,numpy as np,json
from scipy.linalg import eigh
t=pickle.load(open('truth.pkl','rb')); D=pickle.load(open('desc.pkl','rb'))['F']; G=pickle.load(open('gauge.pkl','rb')); F=pickle.load(open('desc2.pkl','rb'))
J=G['Jg']; site=t['site']; P=np.array(t['P'])-1; n=len(J)
S1=np.array([f['S_hh']*f['S_ll'] for f in D]); S2=np.array([f['S_hl']*f['S_lh'] for f in D]); X=np.c_[F['JT'],F['dJ'],S1,S2]
da=np.array([f['d_atom'] for f in D]); dc=np.array([f['d_com'] for f in D])
def H_of(Jv):
    H=np.diag(site.astype(float)); H[P[:,0],P[:,1]]=Jv; H[P[:,1],P[:,0]]=Jv; return H
wt=eigh(H_of(J),eigvals_only=True,subset_by_index=[0,2]); out={}
for seed in range(5):
    r=json.load(open(f'run_new_12_{seed}.json')); Jh=X@np.array(r['coef'])
    # recover TR: known at n=0 isn't stored; recompute FPS
    Z=(X-X.mean(0))/X.std(0); rng=np.random.default_rng(seed); sel=[int(rng.integers(n))]; d=np.linalg.norm(Z-Z[sel[0]],axis=1)
    while len(sel)<12:
        j=int(np.argmax(d)); sel.append(j); d=np.minimum(d,np.linalg.norm(Z-Z[j],axis=1))
    others=np.setdiff1d(np.arange(n),sel); res={}
    for name,o in (('atom',others[np.argsort(da[others])]),('com',others[np.argsort(dc[others])]),('random',np.random.default_rng(100+seed).permutation(others))):
        known=np.zeros(n,bool); known[sel]=True; f=None
        for i in range(0,len(o)+1,25):
            known[o[:i]]=True
            if np.abs(eigh(H_of(np.where(known,J,Jh)),eigvals_only=True,subset_by_index=[0,2])-wt).max()<1: f=i; break
        res[name]=f
    out[seed]=res; print(seed,res,flush=True)
json.dump(out,open('first1meV_new.json','w'))
