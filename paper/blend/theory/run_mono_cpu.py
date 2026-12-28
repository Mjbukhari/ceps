import sys, json, time, numpy as np, os
from pyscf import gto, dft, lib
lib.num_threads(4)
F=json.load(open('/mnt/project-files/y6-unity/inputs/film_mols.json')); SYM=F['sym']
OUT='/mnt/project-files/y6-offline/twist_tddft'
for m in [int(a) for a in sys.argv[1:]]:
    fn=f'{OUT}/fmol_{m:05d}_df.json'
    if os.path.exists(fn): continue
    t0=time.time(); x=np.array(F['xyz'][str(m)],float)
    mol=gto.M(atom=[(s,tuple(p)) for s,p in zip(SYM,x)],basis='6-31g',unit='Angstrom',verbose=3,max_memory=12000,output=f'{OUT}/fmol_{m:05d}_df.log')
    mf=dft.RKS(mol).density_fit(); mf.xc='camb3lyp'; mf.omega=0.10; mf.grids.level=2; mf.conv_tol=1e-8
    e=mf.kernel(); t1=time.time()
    td=mf.TDA(); td.nstates=4; td.conv_tol=1e-5; td.kernel(); t2=time.time()
    E=(np.array(td.e)*27211.386).tolist(); f=np.array(td.oscillator_strength()).tolist()
    json.dump(dict(mol=m,E_meV=E,f=f,scf_s=t1-t0,td_s=t2-t1,converged=bool(mf.converged),nao=mol.nao,note='CPU pyscf, density fitting (def2-universal-jkfit), CAM-B3LYP w=0.10/6-31G TDA, same geometry as Unity'),open(fn,'w'),indent=1)
    print(m,E,f,round(t2-t0),flush=True)
