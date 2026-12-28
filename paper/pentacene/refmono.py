import sys, pickle, numpy as np, time
sys.path.insert(0,'/mnt/project-files/ceps-package/src')
from pyscf import gto, dft, tdscf, lib
from ceps.monomer import Monomer, canonical_signs
lib.num_threads(4)
d=pickle.load(open(sys.argv[1],'rb'))
atoms=[(str(s),tuple(map(float,x))) for s,x in zip(d['sym'],d['ref'])]
t=time.time()
mol=gto.M(atom=atoms,basis='6-31g',unit='Angstrom',verbose=3)
mf=dft.RKS(mol).density_fit(); mf.xc='wb97x'; mf.kernel()
td=tdscf.TDA(mf); td.nstates=4; td.kernel()
print('exc eV',td.e*27.2114, 'osc', td.oscillator_strength())
nocc=mol.nelectron//2; nvir=mf.mo_coeff.shape[1]-nocc
X=np.array([x[0] for x in td.xy])[:2].reshape(2,nocc,nvir)
occ=np.zeros(mf.mo_coeff.shape[1],bool); occ[:nocc]=True
C,X=canonical_signs(mf.mo_coeff,X)
m=Monomer(atoms=atoms,basis='6-31g',C=C,occ=occ,e=td.e[:2],X=X); m.save(sys.argv[2])
print('time',time.time()-t)
