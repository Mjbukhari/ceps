import numpy as np, json, sys
sys.path.insert(0,'/home/user/cheap'); from mapping import map_to_ref, rmsd
from scipy.spatial.distance import cdist
H2MEV=27211.386; A2B=1/0.529177
F=np.load('/home/user/cheap/film_cheap.npy'); pairs=np.load('/home/user/film/film25_pairs.npy'); rms=np.load('/home/user/cheap/film_core_rmsd.npy')
ref=np.load('/home/user/cheap/ref_mol1.npz'); S0=list(ref['heavy_sym']); X0=ref['heavy_xyz']
P=json.load(open('/mnt/project-files/y6-kaggle/y6-ceps-pairs-v2/pairs.json'))
def heavy(m):
    a=P['molecules'][str(m)]; return [s for s,_ in a if s!='H'], np.array([x for s,x in a if s!='H'])
T=[]
for c in sorted(P['pairs']):
    pr=P['pairs'][c]; XS=[]
    for m in (pr['mol_a'],pr['mol_b']):
        S,X=heavy(m); r,p=map_to_ref(S0,X0,S,X); XS.append((X[p],r))
    (XA,ra),(XB,rb)=XS; Di=1/(cdist(XA,XB)*A2B); q=[ref['q1'],ref['q2']]
    T.append([q[0]@Di@q[0]*H2MEV,q[0]@Di@q[1]*H2MEV,q[1]@Di@q[0]*H2MEV,q[1]@Di@q[1]*H2MEV,-(ref['qh']@Di@ref['ql'])*H2MEV,-(ref['ql']@Di@ref['qh'])*H2MEV,pr['min_heavy_dist'],ra,rb])
T=np.array(T)
i,j=pairs[:,0].astype(int),pairs[:,1].astype(int)
D=np.c_[np.abs(F[:,:4]),np.minimum(F[:,4],F[:,5]),np.maximum(F[:,4],F[:,5]),F[:,6],np.maximum(rms[i],rms[j]),np.minimum(rms[i],rms[j])]
DT=np.c_[np.abs(T[:,:4]),np.minimum(T[:,4],T[:,5]),np.maximum(T[:,4],T[:,5]),T[:,6],np.maximum(T[:,7],T[:,8]),np.minimum(T[:,7],T[:,8])]
mu,sd=D.mean(0),D.std(0); Z=(D-mu)/sd; ZT=(DT-mu)/sd
imp=(np.abs(F[:,0])>20)|(np.minimum(F[:,4],F[:,5])<-1100)   # pairs that matter for the lowest states
print('high-impact film pairs',imp.sum(),'of',len(F))
dist=cdist(Z,ZT).min(1); dist[~imp]=-1; pick=[]
used=set()
for k in range(5):
    while True:
        n=int(np.argmax(dist))
        if i[n] not in used and j[n] not in used: break
        dist[n]=-1
    pick.append(n); used|={i[n],j[n]}; dist=np.minimum(dist,cdist(Z,Z[n:n+1])[:,0]); dist[~imp]=-1
print('crystal pairs distance to nearest other crystal pair (spread of training set):',np.round(np.sort(cdist(ZT,ZT)+np.eye(10)*99).T[0][:10].mean(),2))
for n in pick:
    print(f'film pair {n}: mol {i[n]}+{j[n]} J11 {F[n,0]:.1f} meV, e-h {min(F[n,4],F[n,5]):.0f} meV, min dist {F[n,6]:.2f} A, COM {F[n,7]:.1f} A, core rmsd {rms[i[n]]:.2f}/{rms[j[n]]:.2f}, novelty {cdist(Z[n:n+1],ZT).min():.2f}')
np.save('/home/user/cheap/pick5.npy',np.array(pick))
print('novelty of all high-impact pairs vs crystal set: median %.2f, 95%% %.2f'%tuple(np.percentile(cdist(Z[imp],ZT).min(1),[50,95])))
