import os,sys; os.environ['OMP_NUM_THREADS']='1'
import pickle,numpy as np
from pyscf import gto,scf,tdscf,lib
g=pickle.load(open('canon.pkl','rb')); sym=g['sym']
w,nw=int(sys.argv[1]),int(sys.argv[2])
jobs=[(m,g['mols'][m]['xyz']) for m in range(1,801)]+[(0,g['ref'])]
for m,x in jobs[w::nw]:
    f=f'mono/m{m:03d}.npz'
    if os.path.exists(f): continue
    mol=gto.M(atom=[(s,tuple(v)) for s,v in zip(sym,x)],basis='sto-3g',unit='Angstrom',verbose=0)
    mf=scf.RHF(mol); mf.kernel(); td=tdscf.TDA(mf); td.nstates=1; td.kernel()
    nocc=mol.nelectron//2; X=td.xy[0][0]; C=mf.mo_coeff; Co=C[:,:nocc]; Cv=C[:,nocc:]
    T=np.sqrt(2)*Co@X@Cv.T; T=0.5*(T+T.T); S=mol.intor('int1e_ovlp')
    lab=np.array([a[0] for a in mol.ao_labels(fmt=False)])
    def mull(Pm): dd=np.diag(Pm@S); return np.array([dd[lab==a].sum() for a in range(mol.natm)])
    np.savez(f,qt=mull(T),qh=mull(np.outer(C[:,nocc-1],C[:,nocc-1])),ql=mull(np.outer(C[:,nocc],C[:,nocc])),e=td.e[0],xyz=x)
