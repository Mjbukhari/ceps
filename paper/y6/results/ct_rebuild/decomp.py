import json, glob, numpy as np
from pyscf import gto
P=json.load(open('/mnt/project-files/y6-kaggle/y6-ceps-pairs-v2/pairs.json')); MI=P['molecule_info']
base=lambda m:int(MI[str(m)].get('same_as',m))
mono={m:dict(np.load(f'/mnt/project-files/y6-results/mono/mol_0000{m}.npz')) for m in range(1,5)}
for c in ['c01','c03','c05','c06','c07','c09','c10']:
    f=glob.glob(f'/mnt/project-files/y6-results/*/results/dimers/dimer_{c}.npz')[0]; d=np.load(f); at=json.loads(str(d['atoms']))
    mol=gto.M(atom=[(s,tuple(x)) for s,x in at],basis='6-31g',verbose=0); S=mol.intor('int1e_ovlp')
    pr=P['pairs'][c]; A,B=mono[base(pr['mol_a'])],mono[base(pr['mol_b'])]; n=A['C'].shape[0]
    CA=np.zeros((mol.nao,n)); CA[:n]=A['C']; CB=np.zeros((mol.nao,n)); CB[n:]=B['C']
    occ=d['occ']; Co,Cv=d['C'][:,occ],d['C'][:,~occ]; o=A['occ']; h=int(o.sum()-1)
    OoA,OvA,OoB,OvB=Co.T@S@CA[:,o],Cv.T@S@CA[:,~o],Co.T@S@CB[:,o],Cv.T@S@CB[:,~o]
    def le(Oo,Ov,M,k): return Oo@M['X'][k].astype(float)@Ov.T
    def ct(OoD,OvA_,i,a): return np.outer(OoD[:,h-i],OvA_[:,a])
    sets={'model (2 LE each + HOMO-LUMO CT)':[le(OoA,OvA,A,k) for k in (0,1)]+[le(OoB,OvB,B,k) for k in (0,1)]+[ct(OoA,OvB,0,0),ct(OoB,OvA,0,0)]}
    ext=[le(OoA,OvA,A,k) for k in range(4)]+[le(OoB,OvB,B,k) for k in range(4)]
    for i in (0,1,2):
        for a in (0,1,2): ext+=[ct(OoA,OvB,i,a),ct(OoB,OvA,i,a)]
    sets['4 LE each + CT from HOMO..HOMO-2 to LUMO..LUMO+2']=ext
    X=d['X'].astype(float).reshape(len(d['E']),-1)
    out=[]
    for nm,R in sets.items():
        R=np.array([r.ravel() for r in R]); Q,_=np.linalg.qr(R.T)   # orthonormal basis of the configuration space
        w=((Q.T@X.T)**2).sum(0); out.append(f"{nm}: lowest 3 states captured {np.round(w[:3],2)}")
    print(c,'dimer S1-S3 (eV)',np.round(d['E'][:3]*27.2114,3)); [print('   ',s) for s in out]
