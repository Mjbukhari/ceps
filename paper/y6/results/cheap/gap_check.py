import numpy as np, sys, json
from scipy.optimize import minimize
from tblite.interface import Calculator
sys.path.insert(0,'/mnt/project-files/y6-kaggle/tools'); from trunc import truncate
num={'H':1,'C':6,'N':7,'O':8,'F':9,'S':16}; A2B=1/0.529177
def gfn(S,X,grad=False):
    c=Calculator('GFN2-xTB',np.array([num[s] for s in S]),X*A2B); c.set('verbosity',0); r=c.singlepoint()
    e=r.get('orbital-energies')*27.2114; h=np.where(r.get('orbital-occupations')>1)[0][-1]
    return (e[h+1]-e[h], r.get('energy'), r.get('gradient')*A2B) if grad else e[h+1]-e[h]
def opt(S,X,steps=300):
    sh=X.shape
    f=lambda x: (lambda g: (g[1], g[2].ravel()))(gfn(S,x.reshape(sh),True))
    r=minimize(f,X.ravel(),jac=True,method='L-BFGS-B',options={'maxiter':steps,'gtol':5e-4}); return r.x.reshape(sh)
P=json.load(open('/mnt/project-files/y6-kaggle/y6-ceps-pairs-v2/pairs.json'))
a=P['molecules']['1']; S=[s for s,_ in a]; X=np.array([x for s,x in a])
print('crystal mol1 gap %.3f'%gfn(S,X)); Xo=opt(S,X); print('crystal mol1 GFN2-optimized gap %.3f'%gfn(S,Xo),flush=True)
st=np.load('/mnt/project-files/y6-kaggle/y6-film-md/film_start.npz'); Z=list(st['Z'])
F=np.load('/mnt/project-files/y6-results/film_md_v2/film2_frame_0003ps.npz')['X'].astype(float)
o=np.load('/home/user/cheap/film2_gfn2.npy'); g=o[:,1]-o[:,0]
for i in [int(np.argmin(g)), int(np.argsort(g)[len(g)//2])]:
    s,x,_=truncate(Z,F[i]); print(f'film mol {i}: gap {gfn(s,x):.3f}', flush=True)
    xo=opt(s,x,200); d=np.linalg.norm(xo-x,axis=1); print(f'   after GFN2 relaxation: gap {gfn(s,xo):.3f}, atoms moved rms {np.sqrt((d**2).mean()):.2f} A',flush=True)
