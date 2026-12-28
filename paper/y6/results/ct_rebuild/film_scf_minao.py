import numpy as np, sys, json, time
from pyscf import gto, dft, lib
sys.path.insert(0,'/home/user/cheap'); import place as PL
lib.num_threads(int(sys.argv[2]) if len(sys.argv)>2 else 4)
D=np.load('/home/user/cheap/film4_feats.npz'); Cw=D['Cw']
REF=np.load('/mnt/project-files/y6-results/mono/mol_00001.npz'); cfg=None
for s in [int(x) for x in sys.argv[1].split(',')]:
    t=time.time(); atoms,C0,rms,det=PL.place(Cw[s])
    sym=[a for a,_ in atoms]; X=np.array([x for _,x in atoms]); heavy=np.array([a!='H' for a in sym])
    from hfix import fix_h
    Xo=fix_h(sym,X,Cw[s])
    mol=gto.M(atom=[(a,tuple(x)) for a,x in zip(sym,Xo)],basis='6-31g',verbose=4,max_memory=9000)
    mf=dft.RKS(mol).density_fit(auxbasis='def2-universal-jkfit'); mf.xc='camb3lyp'; mf.omega=0.10; mf.grids.level=1; mf.conv_tol=1e-6; mf.max_cycle=40; mf.diis_space=12; mf.level_shift=0.25; mf.damp=0.3; mf.diis_start_cycle=3
    dm0=mf.make_rdm1(C0,np.where(PL.OCC,2.0,0.0)); mf.init_guess='minao'; mf.kernel()
    np.savez(f'/home/user/cheap/film_scf/scf_{s}.npz',C=mf.mo_coeff,mo_energy=mf.mo_energy,occ=mf.mo_occ>0,X=Xo,sym=np.array(sym),conv=mf.converged)
    h=PL.H; e=mf.mo_energy*27211.4
    print(s,'%.0f s'%(time.time()-t),'conv',mf.converged,'gap %.0f  L+1-L %.0f'%(e[h+1]-e[h],e[h+2]-e[h+1]),flush=True)
