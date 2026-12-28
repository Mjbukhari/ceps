import json, numpy as np, sys
from pyscf import gto
from scipy.spatial.distance import cdist
sys.path.insert(0,'/home/user/cheap'); import place as PL, ct_model_q
H2MEV=27211.386; A2B=1/0.529177
mol=gto.M(atom=PL.REF_ATOMS,basis='6-31g',verbose=0); S=mol.intor('int1e_ovlp'); lab=np.array([a for a,*_ in mol.ao_labels(fmt=False)])
C=PL.C0; o=PL.OCC; Co,Cv=C[:,o],C[:,~o]
def mull(Pm): return np.bincount(lab,np.diag(Pm@S),mol.natm)
DQ=[mull(Cv@(PL.X0[k].T@PL.X0[k])@Cv.T - Co@(PL.X0[k]@PL.X0[k].T)@Co.T) for k in (0,1)]   # electron gain minus hole, per atom
Q0=np.array(ct_model_q.q0); QH=mull(np.outer(C[:,PL.H],C[:,PL.H])); QL=mull(np.outer(C[:,PL.H+1],C[:,PL.H+1]))
np.savez('/home/user/cheap/ref_atom_charges.npz',dq0=DQ[0],dq1=DQ[1],q0=Q0,qh=QH,ql=QL)
def es_shift(XA,XB,k):   # shift of LE_k on A in B's ground-state field (meV); XA, XB all-atom positions (A)
    return -(DQ[k]@(1/(cdist(XA,XB)*A2B))@Q0)*H2MEV    # electron density change -dq feels potential: energy = sum(-dq)*phi? see note
if __name__=='__main__':
    D=json.load(open('/home/user/cheap/calib.json')); E=json.load(open('/home/user/cheap/mono_E.json'))
    from calib import placed
    P=json.load(open('/mnt/project-files/y6-kaggle/y6-ceps-pairs-v2/pairs.json'))
    rows=[]
    for c,v in D.items():
        pr=P['pairs'][c]; A=placed(pr['mol_a']); B=placed(pr['mol_b'])
        XA=np.array([x for s,x in A[0]]); XB=np.array([x for s,x in B[0]])
        for side,(Xs,Xo,b) in (('A',(XA,XB,v['bases'][0])),('B',(XB,XA,v['bases'][1]))):
            for k in (0,1):
                key=f'LE_{side}{k+1}|LE_{side}{k+1}'
                if key in v['H']: rows.append((c,k,es_shift(Xs,Xo,k),v['f']['S_hh']**2+v['f']['S_ll']**2,v['H'][key]-E[str(b)][k]))
    for k in (0,1):
        R=[r for r in rows if r[1]==k]; y=np.array([r[4] for r in R]); pc=[r[0] for r in R]
        for name,X in (('constant',np.ones((len(R),1))),('constant + electrostatic',np.c_[np.ones(len(R)),[r[2] for r in R]]),('electrostatic only (slope 1)',None)):
            e=[]
            for i in range(len(y)):
                m=np.array([p!=pc[i] for p in pc])
                if X is None: e.append(y[i]-R[i][2]); continue
                w=np.linalg.lstsq(X[m],y[m],rcond=None)[0]; e.append(y[i]-X[i]@w)
            e=np.array(e); print(f'S{k+1} site shift, {name}: held-out rms {np.sqrt(np.mean(e**2)):.1f}, max {np.abs(e).max():.1f} meV')
        print('   data (pair, electrostatic, TDDFT shift):',[(r[0],round(r[2]),round(r[4])) for r in R])
