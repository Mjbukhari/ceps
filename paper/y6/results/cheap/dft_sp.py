import numpy as np, time, sys
from pyscf import gto, dft
d=np.load('/home/user/cheap/gfn2_geoms.npz'); X=d['X']; E=d['E']; nums=d['nums']
sym={1:'H',6:'C',7:'N',8:'O',9:'F',16:'S'}
idx=[int(a) for a in sys.argv[1:]] if len(sys.argv)>1 else range(len(X))
for k in idx:
    t=time.time()
    mol=gto.M(atom=[(sym[z],tuple(x)) for z,x in zip(nums,X[k])],basis='6-31g*',verbose=0)
    mf=dft.RKS(mol).density_fit(); mf.xc='wb97x-d3bj' if False else 'b3lyp'; mf.conv_tol=1e-8
    e=mf.kernel()
    print(f'{E[k,0]:5.0f} deg  B3LYP/6-31G* {e:.8f} Ha  conv {mf.converged}  {time.time()-t:.0f}s',flush=True)
