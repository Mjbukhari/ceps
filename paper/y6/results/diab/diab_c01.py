import json, numpy as np, sys
sys.path.insert(0,'/mnt/project-files/y6-kaggle')
from diab_local import load, diabatize
P=json.load(open('/mnt/project-files/y6-kaggle/y6-ceps-pairs-v2/pairs.json'))
pr=P['pairs']['c01']; print('c01', pr)
dim=load('/mnt/project-files/y6-results/gpu_batch1/results/dimers/dimer_c01.npz')
A=load('/mnt/project-files/y6-results/../y6-kaggle/results/mol_00001.npz')
at=json.loads(str(dim['atoms'])); am=json.loads(str(A['atoms']))
na=len(am); xa=np.array([x for s,x in at[:na]]); xm=np.array([x for s,x in am]); xb=np.array([x for s,x in at[na:]])
print('A symbols match', [s for s,_ in at[:na]]==[s for s,_ in am], 'A rmsd', np.sqrt(((xa-xm)**2).sum(1).mean()))
t=(xb-xm).mean(0); print('B = A shifted by', t.round(3), 'resid', np.abs(xb-xm-t).max())
print('dimer E (eV)', (dim['E']*27.211386).round(3)); print('f', dim['f'].round(2))
for nle in (1,2):
    H,cap=diabatize(dim,A,A,nle)
    print(f'\n n_le={nle}: captured weight per diabat', cap.round(3))
    print(np.array2string(H.round(0),max_line_width=200))
# keep only diabats that the 10 dimer states actually contain
import diab_local as dl
def diab_keep(dim,A,B,nle,thr=0.5):
    H,cap=dl.diabatize(dim,A,B,nle)
    return cap
from pyscf import gto
cfg=json.loads(str(dim['cfg'])); mol=gto.M(atom=[(s,tuple(x)) for s,x in at],basis=cfg['basis'],verbose=0)
S=mol.intor('int1e_ovlp'); nA=A['C'].shape[0]
CA=np.zeros((mol.nao,A['C'].shape[1])); CA[:nA]=A['C']; CB=np.zeros_like(CA); CB[nA:]=A['C']
occ=dim['occ']; Co,Cv=dim['C'][:,occ],dim['C'][:,~occ]; o=A['occ']
OoA,OvA,OoB,OvB=Co.T@S@CA[:,o],Cv.T@S@CA[:,~o],Co.T@S@CB[:,o],Cv.T@S@CB[:,~o]
names=['LE_A1','LE_A2','LE_B1','LE_B2','CT_A->B','CT_B->A']
refs=[OoA@A['X'][k].astype(float)@OvA.T for k in range(2)]+[OoB@A['X'][k].astype(float)@OvB.T for k in range(2)]
h=o.sum()-1; refs+= [np.outer(OoA[:,h],OvB[:,0]), np.outer(OoB[:,h],OvA[:,0])]
R=np.array([r.ravel()/np.linalg.norm(r) for r in refs]); X=dim['X'].astype(float); Pm=R@X.reshape(len(X),-1).T
cap=(Pm**2).sum(1); keep=cap>0.5; Pk=Pm[keep]; w,V=np.linalg.eigh(Pk@Pk.T); D=V@np.diag(w**-.5)@V.T@Pk
H=D@np.diag(dim['E'])@D.T*27211.386; H=.5*(H+H.T)
print('\nkept', [n for n,k in zip(names,keep) if k], 'captured', cap[keep].round(3))
print(np.array2string(H.round(1),max_line_width=200))
# CT state energy by where it sits in the dimer list
print('CT_A->B weight in each of the 10 states', (Pm[4]**2).round(3))
print('CT_B->A weight in each of the 10 states', (Pm[5]**2).round(3))
