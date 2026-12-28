import json, numpy as np
from pyscf import gto
from scipy.spatial.distance import cdist
d=np.load('/mnt/project-files/y6-kaggle/results/mol_00001.npz')
atoms=json.loads(str(d['atoms'])); cfg=json.loads(str(d['cfg']))
mol=gto.M(atom=[(s,tuple(x)) for s,x in atoms],basis=cfg['basis'],verbose=0)
C=d['C']; occ=d['occ']; X=d['X'].astype(float); E=d['E']; f=d['f']
Co,Cv=C[:,occ],C[:,~occ]
R=mol.atom_coords()  # bohr
vdw={'H':1.2,'C':1.7,'N':1.55,'O':1.52,'F':1.47,'S':1.8}
rad=np.array([vdw[s] for s,_ in atoms])/0.529177
# grid: points on shells 1.4,1.6,1.8,2.0 x vdW, Lebedev-like via fibonacci
def fib(n):
    i=np.arange(n)+.5; ph=np.arccos(1-2*i/n); th=np.pi*(1+5**.5)*i
    return np.c_[np.cos(th)*np.sin(ph),np.sin(th)*np.sin(ph),np.cos(ph)]
pts=[]
for sc in (1.4,1.6,1.8,2.0):
    for a in range(len(R)):
        p=R[a]+sc*rad[a]*fib(40); D=cdist(p,R)
        p=p[(D>=sc*rad[None,:]-1e-6).all(1)]; pts.append(p)
pts=np.vstack(pts); print('ESP points',len(pts))
heavy=[i for i,(s,_) in enumerate(atoms) if s!='H']
# H -> bonded heavy atom
Dm=cdist(R,R); par=np.array([i if atoms[i][0]!='H' else heavy[np.argmin(Dm[i,heavy])] for i in range(len(atoms))])
A=1/cdist(pts,R)
out={}
for k in range(4):
    T=np.sqrt(2)*Co@X[k]@Cv.T; T=.5*(T+T.T)  # AO transition density
    V=np.zeros(len(pts))
    for i0 in range(0,len(pts),2000):
        p=pts[i0:i0+2000]; ints=mol.intor('int1e_grids',grids=p)
        V[i0:i0+2000]=-np.einsum('gij,ij->g',ints,T)
    # constrained LSQ: sum q = 0
    M=np.block([[A.T@A,np.ones((len(R),1))],[np.ones((1,len(R))),np.zeros((1,1))]])
    q=np.linalg.solve(M,np.r_[A.T@V,0])[:-1]
    rel=np.linalg.norm(A@q-V)/np.linalg.norm(V)
    mu_q=q@R; mu=-np.einsum('xij,ij->x',mol.intor('int1e_r'),T)
    fq=2/3*E[k]*(mu_q@mu_q); qh=np.bincount(par,q,len(R))[heavy]
    print(f'S{k+1}: E {E[k]*27.2114:.3f} eV  f TDDFT {f[k]:.2f}  f from charges {fq:.2f}  dipole |mu| {np.linalg.norm(mu):.2f} vs {np.linalg.norm(mu_q):.2f} au  ESP fit error {rel:.3f}')
    out[f'q{k+1}']=qh
# frontier orbital populations on heavy atoms (Mulliken) for CT Coulomb
S=mol.intor('int1e_ovlp'); h=np.where(occ)[0][-1]; l=h+1
lab=np.array([a for a,*_ in mol.ao_labels(fmt=False)])
for nm,c in (('qh',C[:,h]),('ql',C[:,l])):
    pop=c*(S@c); pa=np.bincount(lab,pop,len(R)); out[nm]=np.bincount(par,pa,len(R))[heavy]
out['heavy_xyz']=R[heavy]*0.529177; out['heavy_sym']=np.array([atoms[i][0] for i in heavy])
out['eH']=d['mo_energy'][h]; out['eL']=d['mo_energy'][l]
np.savez('/home/user/cheap/ref_mol1.npz',**out); print('HOMO,LUMO (eV)',out['eH']*27.2114,out['eL']*27.2114)
