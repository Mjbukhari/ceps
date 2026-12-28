import json, numpy as np, sys
sys.path.insert(0,'/home/user/cheap'); from mapping import map_to_ref
from scipy.spatial.distance import cdist
H2MEV=27211.386; A2B=1/0.529177
ref=np.load('/home/user/cheap/ref_mol1.npz'); S0=list(ref['heavy_sym']); X0=ref['heavy_xyz']
P=json.load(open('/mnt/project-files/y6-kaggle/y6-ceps-pairs-v2/pairs.json'))
def heavy(m):
    a=P['molecules'][str(m)]; return [s for s,_ in a if s!='H'], np.array([x for s,x in a if s!='H'])
perm={}
def place(m):
    S,X=heavy(m); r,p=map_to_ref(S0,X0,S,X); return X[p], r
for c in sorted(P['pairs']):
    pr=P['pairs'][c]; XA,ra=place(pr['mol_a']); XB,rb=place(pr['mol_b'])
    Dinv=1/(cdist(XA,XB)*A2B)
    J=[[ref[f'q{a}']@Dinv@ref[f'q{b}']*H2MEV for b in (1,2)] for a in (1,2)]
    eh=-(ref['qh']@Dinv@ref['ql'])*H2MEV; he=-(ref['ql']@Dinv@ref['qh'])*H2MEV
    print(f"{c}: COM {pr['com_dist']:5.1f} A  rmsd to mol1 {ra:.2f}/{rb:.2f}  J11 {J[0][0]:7.1f}  J12 {J[0][1]:6.1f} J21 {J[1][0]:6.1f} J22 {J[1][1]:6.1f} meV   e-h Coulomb A->B {eh:6.0f} B->A {he:6.0f} meV")
