"""Rigid (proper or improper) placement of the reference monomer (crystal mol 1) on a target heavy-atom frame."""
import os as _os; _HERE=_os.path.dirname(_os.path.abspath(__file__))
import json, numpy as np
from pyscf import gto
REF=np.load(_os.path.join(_HERE,'ref_mol_00001.npz'))
REF_ATOMS=json.loads(str(REF['atoms'])); REF_SYM=[s for s,_ in REF_ATOMS]; REF_X=np.array([x for s,x in REF_ATOMS])
HEAVY=[i for i,s in enumerate(REF_SYM) if s!='H']
_mol=gto.M(atom=[(s,tuple(x)) for s,x in REF_ATOMS],basis='6-31g',verbose=0)
NAO=_mol.nao; S0=_mol.intor('int1e_ovlp')
C0=REF['C'].astype(float); OCC=REF['occ'].astype(bool); X0=REF['X'].astype(float)[:2]; X0/=np.linalg.norm(X0.reshape(2,-1),axis=1)[:,None,None]
H=int(OCC.sum()-1)
_pblocks=[]
for ib in range(_mol.nbas):
    l=_mol.bas_angular(ib); p0=_mol.ao_loc[ib]
    if l==1:
        for c in range(_mol.bas_nctr(ib)): _pblocks.append(slice(p0+3*c,p0+3*c+3))
def kabsch_any(P,Q):
    pc,qc=P.mean(0),Q.mean(0); U,s,Vt=np.linalg.svd((P-pc).T@(Q-qc)); R=Vt.T@U.T   # allows reflection
    return R, qc-R@pc
def place(target_heavy):
    """target_heavy: (67,3) heavy-atom coordinates in REF heavy order. Returns atoms, MO coefficients (AO order of placed copy), rms, det."""
    R,t=kabsch_any(REF_X[HEAVY],target_heavy)
    Xp=REF_X@R.T+t; rms=np.sqrt(((Xp[HEAVY]-target_heavy)**2).sum(1).mean())
    T=np.eye(NAO)
    for sl in _pblocks: T[sl,sl]=R
    return [(s,tuple(x)) for s,x in zip(REF_SYM,Xp)], T@C0, rms, np.linalg.det(R)
