"""Extended configuration block: 4 LE per molecule + CT channels HOMO..HOMO-2 -> LUMO..LUMO+2 both ways (26 configs),
H = V^T A V with the dimer's own TDA operator; checks whether it reproduces the dimer's TDDFT states."""
import json, glob, numpy as np, time, sys, os
from pyscf import gto, dft, tdscf, lib
lib.num_threads(4); H2MEV=27211.386
P=json.load(open('/mnt/project-files/y6-kaggle/y6-ceps-pairs-v2/pairs.json')); MI=P['molecule_info']
base=lambda m:int(MI[str(m)].get('same_as',m))
mono={m:dict(np.load(f'/mnt/project-files/y6-results/mono/mol_0000{m}.npz')) for m in range(1,5)}
for c in sys.argv[1].split(','):
    t=time.time(); f=glob.glob(f'/mnt/project-files/y6-results/*/results/dimers/dimer_{c}.npz')[0]; d=np.load(f)
    at=json.loads(str(d['atoms'])); cfg=json.loads(str(d['cfg']))
    mol=gto.M(atom=[(s,tuple(x)) for s,x in at],basis=cfg['basis'],verbose=0,max_memory=11000)
    mf=dft.RKS(mol); mf.xc='camb3lyp'; mf.omega=cfg['omega']; mf.grids.level=cfg['grid_level']
    mf.mo_coeff=d['C']; mf.mo_occ=np.where(d['occ'],2.0,0.0); mf.mo_energy=d['mo_energy']; mf.converged=True
    vind,_=tdscf.TDA(mf).gen_vind(mf)
    pr=P['pairs'][c]; A,B=mono[base(pr['mol_a'])],mono[base(pr['mol_b'])]
    S=mol.intor('int1e_ovlp'); n=A['C'].shape[0]
    CA=np.zeros((mol.nao,n)); CA[:n]=A['C']; CB=np.zeros((mol.nao,n)); CB[n:]=B['C']
    occ=d['occ']; Co,Cv=d['C'][:,occ],d['C'][:,~occ]; o=A['occ']; h=int(o.sum()-1)
    OoA,OvA,OoB,OvB=Co.T@S@CA[:,o],Cv.T@S@CA[:,~o],Co.T@S@CB[:,o],Cv.T@S@CB[:,~o]
    refs,lab=[],[]
    for k in range(4): refs.append(OoA@A['X'][k].astype(float)@OvA.T); lab.append(f'LE_A{k+1}')
    for k in range(4): refs.append(OoB@B['X'][k].astype(float)@OvB.T); lab.append(f'LE_B{k+1}')
    for i in range(3):
        for a in range(3):
            refs.append(np.outer(OoA[:,h-i],OvB[:,a])); lab.append(f'CT_AB_{i}{a}')
            refs.append(np.outer(OoB[:,h-i],OvA[:,a])); lab.append(f'CT_BA_{i}{a}')
    R=np.array([r.ravel() for r in refs]); AR=vind(R)
    Sm=R@R.T; Hm=.5*(R@AR.T+(R@AR.T).T); w,U=np.linalg.eigh(Sm); L=U@np.diag(w**-.5)@U.T; Hd=L@Hm@L*H2MEV
    ev=np.linalg.eigvalsh(Hd)
    np.savez(f'/home/user/cheap/ext_{c}.npz',H=Hd,labels=np.array(lab),ev=ev,E_dimer=d['E']*H2MEV,seconds=time.time()-t)
    print(c,'%.0f s'%(time.time()-t),'26-config block lowest',np.round(ev[:4]),'dimer TDDFT',np.round(d['E'][:4]*H2MEV),flush=True)
