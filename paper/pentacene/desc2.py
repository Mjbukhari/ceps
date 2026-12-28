import sys, pickle, numpy as np, time
sys.path.insert(0,'/mnt/project-files/ceps-package/src')
from pyscf import gto, lib; lib.num_threads(1)
from ceps.monomer import Monomer, rotate_monomer
from ceps.descriptors import monomer_properties
from ceps.constants import BOHR_TO_ANGSTROM, HARTREE_TO_MEV
from multiprocessing import Pool
g=pickle.load(open('canon.pkl','rb')); t=pickle.load(open('truth.pkl','rb')); L=g['L']; M=g['mols']; sym=g['sym']
ref=Monomer.from_npz('ref_pentacene.npz'); P0=monomer_properties(ref); qt=P0['qt']
def mono(i,shift=np.zeros(3)):
    return rotate_monomer(ref,[(str(s),tuple(x)) for s,x in zip(sym,M[i]['fit']+shift)])
def coul(qa,xa,qb,xb):
    r=np.linalg.norm(xa[:,None]-xb[None],axis=-1)/BOHR_TO_ANGSTROM; return float(qa@(1/r)@qb)*HARTREE_TO_MEV
def work(p):
    a,b=p; d=M[b]['fit'].mean(0)-M[a]['fit'].mean(0); s=-L*np.round(d/L)
    A=mono(a); B=mono(b,s)
    ma=gto.M(atom=A.atoms,basis='6-31g',unit='Angstrom',verbose=0); mb=gto.M(atom=B.atoms,basis='6-31g',unit='Angstrom',verbose=0)
    S=gto.intor_cross('int1e_ovlp',ma,mb); h=A.homo
    ha,la,hb,lb=A.C[:,h],A.C[:,h+1],B.C[:,h],B.C[:,h+1]
    xa=M[a]['fit']; xb=M[b]['fit']+s
    # also Jc on actual (non-rigid) atom positions, same charges
    ra=M[a]['xyz']; rb=M[b]['xyz']+s
    return dict(S_hh=ha@S@hb,S_ll=la@S@lb,S_hl=ha@S@lb,S_lh=la@S@hb,Jc=coul(qt,xa,qt,xb),Jc_act=coul(qt,ra,qt,rb),
                d_com=float(np.linalg.norm(d+s)),d_atom=float(np.linalg.norm(ra[:,None]-rb[None],axis=-1).min()))
if __name__=='__main__':
    t0=time.time(); print(work(t['P'][0]),time.time()-t0,flush=True)
    F=[work(p) for p in t["P"]]
    print('time',time.time()-t0)
    pickle.dump(dict(F=F,qt=qt,P0={k:P0[k] for k in ('qt','qh','ql','xyz')}),open('desc.pkl','wb'))
