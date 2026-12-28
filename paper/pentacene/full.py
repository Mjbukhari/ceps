import pickle,numpy as np,json
from scipy.linalg import eigh
t=pickle.load(open('truth.pkl','rb')); D=pickle.load(open('desc.pkl','rb'))['F']; G=pickle.load(open('gauge.pkl','rb'))
J=G['Jg']; site=t['site']; P=np.array(t['P'])-1; n=len(J)
r=json.load(open('run_jc_24_0.json')); c=r['coef'][0]; jc=np.array([f['Jc'] for f in D]); Jhat=c*jc
rng=np.random.default_rng(0); TR=list(rng.choice(n,24,replace=False)); others=np.setdiff1d(np.arange(n),TR)
da=np.array([f['d_atom'] for f in D]); dc=np.array([f['d_com'] for f in D])
def H_of(Jv):
    H=np.diag(site.astype(float)); H[P[:,0],P[:,1]]=Jv; H[P[:,1],P[:,0]]=Jv; return H
wt,Vt=eigh(H_of(J),subset_by_index=[0,2])
pr=1/np.sum(Vt**4,0); print('participation ratio lowest3',np.round(pr,1),'top molecules',[list(np.argsort(-Vt[:,k]**2)[:4]+1) for k in range(3)])
def curve(order,stepsz=100):
    known=np.zeros(n,bool); known[TR]=True; out=[]
    for i in range(0,len(order)+1,stepsz):
        known[order[:i]]=True; w=eigh(H_of(np.where(known,J,Jhat)),eigvals_only=True,subset_by_index=[0,2]); out.append((i,float(np.abs(w-wt).max())))
    return out
for name,o in (('atom',others[np.argsort(da[others])]),('com',others[np.argsort(dc[others])]),('random',rng.permutation(others))):
    cv=curve(o); f1=next((i for i,e in cv if e<1),None); print(name,'steps to err<1 meV (100-step grid):',f1,' err at 1000/2000/3000/4000:',[round(e,2) for i,e in cv if i in (1000,2000,3000,4000)])
