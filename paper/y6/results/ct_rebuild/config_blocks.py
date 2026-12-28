"""Configuration (fragment-excitation) diabatic blocks: H = V^T A V for the 6 fragment configurations
(LE_A1, LE_A2, LE_B1, LE_B2, CT_AB, CT_BA) built from the monomers and expressed in the dimer's MO space.
A is the dimer's own TDA (CAM-B3LYP, omega 0.10) operator, applied once per vector. No eigenstates are needed,
so no captured-weight truncation."""
import json, glob, numpy as np, time, sys, os
from pyscf import gto, dft, tdscf, lib
lib.num_threads(int(os.environ.get('NT','4')))
H2MEV=27211.386
P=json.load(open('/mnt/project-files/y6-kaggle/y6-ceps-pairs-v2/pairs.json')); MI=P['molecule_info']
base=lambda m:int(MI[str(m)].get('same_as',m))
mono={m:dict(np.load(f'/mnt/project-files/y6-results/mono/mol_0000{m}.npz')) for m in range(1,5)}
order=sys.argv[1].split(',')
for c in order:
    out=f'/home/user/cheap/config_{c}.npz'
    if os.path.exists(out): continue
    t=time.time()
    f=glob.glob(f'/mnt/project-files/y6-results/*/results/dimers/dimer_{c}.npz')[0]; d=np.load(f)
    at=json.loads(str(d['atoms'])); cfg=json.loads(str(d['cfg']))
    mol=gto.M(atom=[(s,tuple(x)) for s,x in at],basis=cfg['basis'],verbose=0,max_memory=11000)
    mf=dft.RKS(mol); mf.xc='camb3lyp'; mf.omega=cfg['omega']; mf.grids.level=cfg['grid_level']
    mf.mo_coeff=d['C']; mf.mo_occ=np.where(d['occ'],2.0,0.0); mf.mo_energy=d['mo_energy']; mf.converged=True
    td=tdscf.TDA(mf); vind,_=td.gen_vind(mf)
    pr=P['pairs'][c]; A,B=mono[base(pr['mol_a'])],mono[base(pr['mol_b'])]
    S=mol.intor('int1e_ovlp'); nA=A['C'].shape[0]
    CA=np.zeros((mol.nao,nA)); CA[:nA]=A['C']; CB=np.zeros((mol.nao,nA)); CB[nA:]=B['C']
    occ=d['occ']; Co,Cv=d['C'][:,occ],d['C'][:,~occ]; o=A['occ']; h=int(o.sum()-1)
    OoA,OvA,OoB,OvB=Co.T@S@CA[:,o],Cv.T@S@CA[:,~o],Co.T@S@CB[:,o],Cv.T@S@CB[:,~o]
    refs=[OoA@A['X'][k].astype(float)@OvA.T for k in range(2)]+[OoB@B['X'][k].astype(float)@OvB.T for k in range(2)]
    refs+=[np.outer(OoA[:,h],OvB[:,0]),np.outer(OoB[:,h],OvA[:,0])]
    R=np.array([r.ravel() for r in refs]); norms=np.linalg.norm(R,axis=1)
    AR=vind(R)                                    # one batched application of the dimer TDA operator
    Sm=R@R.T; Hm=R@AR.T; Hm=.5*(Hm+Hm.T)
    w,U=np.linalg.eigh(Sm); L=U@np.diag(w**-.5)@U.T  # Loewdin orthonormalisation
    Hd=L@Hm@L*H2MEV
    # how well the 6-state block reproduces the dimer's own lowest TDDFT states
    ev=np.linalg.eigvalsh(Hd)
    np.savez(out,H=Hd,norms=norms,ev=ev,E_dimer=d['E']*H2MEV,seconds=time.time()-t)
    print(c,'done in %.0f s; norms in dimer space'%(time.time()-t),np.round(norms,3),'block eigenvalues',np.round(ev[:3]),'dimer TDDFT',np.round(d['E'][:3]*H2MEV),flush=True)
