import pickle,numpy as np,json
from scipy.linalg import eigh
t=pickle.load(open('truth.pkl','rb')); D=pickle.load(open('desc.pkl','rb'))['F']; G=pickle.load(open('gauge.pkl','rb'))
J=G['Jg']; site=t['site']; P=np.array(t['P'])-1; n=len(J)
jc=np.array([f['Jc'] for f in D]); da=np.array([f['d_atom'] for f in D]); dc=np.array([f['d_com'] for f in D])
def H_of(Jv):
    H=np.diag(site.astype(float)); H[P[:,0],P[:,1]]=Jv; H[P[:,1],P[:,0]]=Jv; return H
wt=eigh(H_of(J),eigvals_only=True,subset_by_index=[0,2]); out={}
for seed in range(10):
    r=json.load(open(f'run_jc_24_{seed}.json')); Jhat=r['coef'][0]*jc
    rng=np.random.default_rng(seed); TR=list(rng.choice(n,24,replace=False)); others=np.setdiff1d(np.arange(n),TR)
    res={}
    for name,o in (('atom',others[np.argsort(da[others])]),('com',others[np.argsort(dc[others])]),('random',np.random.default_rng(100+seed).permutation(others))):
        known=np.zeros(n,bool); known[TR]=True; f=None
        for i in range(0,len(o)+1,25):
            known[o[:i]]=True; e=np.abs(eigh(H_of(np.where(known,J,Jhat)),eigvals_only=True,subset_by_index=[0,2])-wt).max()
            if e<1: f=i; break
        res[name]=f
    out[seed]=res; print(seed,res,flush=True)
json.dump(out,open('first1meV.json','w'))
for k in ('atom','com','random'):
    v=[out[s][k] for s in out]; print(k,'median',np.median(v),'range',min(v),max(v))
