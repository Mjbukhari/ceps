import json, numpy as np, sys, glob
from pyscf import gto
H2MEV=27211.386
P=json.load(open('/mnt/project-files/y6-kaggle/y6-ceps-pairs-v2/pairs.json')); MI=P['molecule_info']
base=lambda m: int(MI[str(m)].get('same_as',m))
mono={m:dict(np.load(f'/mnt/project-files/y6-results/mono/mol_0000{m}.npz')) for m in range(1,5)}
names=['LE_A1','LE_A2','LE_B1','LE_B2','CT_A->B','CT_B->A']
res={}
for f in sorted(glob.glob('/mnt/project-files/y6-results/*/results/dimers/dimer_c*.npz')):
    c=f.split('_')[-1][:-4]
    if c in res: continue
    dim=dict(np.load(f)); pr=P['pairs'][c]; A=mono[base(pr['mol_a'])]; B=mono[base(pr['mol_b'])]
    at=json.loads(str(dim['atoms'])); na=len(json.loads(str(A['atoms'])))
    xa=np.array([x for s,x in at[:na]]); xb=np.array([x for s,x in at[na:]])
    xA=np.array([x for s,x in json.loads(str(A['atoms']))]); xB=np.array([x for s,x in json.loads(str(B['atoms']))])
    tA=(xa-xA).mean(0); tB=(xb-xB).mean(0)
    assert np.abs(xa-xA-tA).max()<1e-4 and np.abs(xb-xB-tB).max()<1e-4, c
    cfg=json.loads(str(dim['cfg'])); mol=gto.M(atom=[(s,tuple(x)) for s,x in at],basis=cfg['basis'],verbose=0)
    S=mol.intor('int1e_ovlp'); nA=A['C'].shape[0]
    CA=np.zeros((mol.nao,nA)); CA[:nA]=A['C']; CB=np.zeros((mol.nao,nA)); CB[nA:]=B['C']
    occ=dim['occ']; Co,Cv=dim['C'][:,occ],dim['C'][:,~occ]; o=A['occ']; h=o.sum()-1
    OoA,OvA,OoB,OvB=Co.T@S@CA[:,o],Cv.T@S@CA[:,~o],Co.T@S@CB[:,o],Cv.T@S@CB[:,~o]
    refs=[OoA@A['X'][k].astype(float)@OvA.T for k in range(2)]+[OoB@B['X'][k].astype(float)@OvB.T for k in range(2)]
    refs+=[np.outer(OoA[:,h],OvB[:,0]),np.outer(OoB[:,h],OvA[:,0])]
    R=np.array([r.ravel()/np.linalg.norm(r) for r in refs]); X=dim['X'].astype(float); Pm=R@X.reshape(len(X),-1).T
    cap=(Pm**2).sum(1); keep=cap>0.5; Pk=Pm[keep]; w,V=np.linalg.eigh(Pk@Pk.T); D=V@np.diag(w**-.5)@V.T@Pk
    H=D@np.diag(dim['E'])@D.T*H2MEV; H=.5*(H+H.T)
    kept=[n for n,k in zip(names,keep) if k]
    res[c]=dict(bases=[base(pr['mol_a']),base(pr['mol_b'])],kept=kept,cap=cap.round(3).tolist(),H=H.round(2).tolist(),E_dimer_eV=(dim['E']*27.2114).round(4).tolist())
    print(f"\n{c} bases {res[c]['bases']} COM {pr['com_dist']} A  captured {dict(zip(names,cap.round(3)))}")
    print(' kept',kept); print(np.array2string(H.round(1),max_line_width=220))
json.dump(res,open('/mnt/project-files/y6-results/diab/diab_blocks.json','w'),indent=1)
