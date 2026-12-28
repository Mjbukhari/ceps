import sys, pickle, numpy as np
sys.path.insert(0,'/mnt/project-files/ceps-package/src')
from pyscf import gto, lib
from ceps.monomer import Monomer
lib.num_threads(4)
ref=Monomer.from_npz('ref_pentacene.npz')
mol=gto.M(atom=ref.atoms,basis='6-31g',unit='Angstrom',verbose=0)
C=ref.C; occ=ref.occ; X=ref.X[0]; Co=C[:,occ]; Cv=C[:,~occ][:,:X.shape[1]]
T=np.sqrt(2)*Co@X@Cv.T; T=0.5*(T+T.T)
xyz=mol.atom_coords()  # bohr
vdw={'C':1.70,'H':1.20}; rad=np.array([vdw[mol.atom_symbol(i)] for i in range(mol.natm)])/0.52917721
# Merz-Kollman-like shells
def sphere(n):
    i=np.arange(n)+0.5; phi=np.arccos(1-2*i/n); th=np.pi*(1+5**0.5)*i
    return np.c_[np.cos(th)*np.sin(phi),np.sin(th)*np.sin(phi),np.cos(phi)]
pts=[]
for f in (1.4,1.6,1.8,2.0,2.5,3.0):
    for a in range(mol.natm):
        p=xyz[a]+f*rad[a]*sphere(int(40*f*f))
        d=np.linalg.norm(p[:,None]-xyz[None],axis=-1)/(rad[None]*f)
        pts.append(p[(d>=0.999).all(1)])
pts=np.vstack(pts); print('grid points',len(pts))
V=np.einsum('gij,ij->g',mol.intor('int1e_grids',grids=pts),T)   # <i|1/|r-g||j> contracted
A=1/np.linalg.norm(pts[:,None]-xyz[None],axis=-1)
# constrained LSQ sum q=0
n=mol.natm; M=np.zeros((n+1,n+1)); M[:n,:n]=A.T@A; M[:n,n]=1; M[n,:n]=1
q=np.linalg.solve(M,np.r_[A.T@V,0])[:n]
rel=np.linalg.norm(A@q-V)/np.linalg.norm(V); print('ESP fit rel err',rel)
mu_t=np.einsum('xij,ij->x',mol.intor('int1e_r'),T); mu_q=q@xyz; 
from ceps.descriptors import monomer_properties
qm=monomer_properties(ref)['qt']; mu_m=qm@xyz
print('dipole |mu| exact %.3f TrESP %.3f Mulliken %.3f (au)'%(np.linalg.norm(mu_t),np.linalg.norm(mu_q),np.linalg.norm(mu_m)))
np.save('q_tresp.npy',q); np.save('T_ref.npy',T)
