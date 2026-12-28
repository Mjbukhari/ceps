import sys, numpy as np, pickle
sys.path.insert(0,'/home/user/work/code')
import exciton_pairs as ep
from pyscf import gto
from load import mols, pairs, kind
BOHR=0.52917721
ref={n:dict(np.load(f'/tmp/zipdata/11/out/ref_mono_{n}rings.npz')) for n in (4,5)}
def mono(m):
    rec=mols[m]; d=ep.rotate_monomer(ref[rec['n_rings']],rec,'6-31g')
    atoms=ep.atoms_of(mols,[m]); mol=gto.M(atom=atoms,basis='6-31g',unit='Angstrom',verbose=0)
    S=mol.intor('int1e_ovlp'); C=d['C']; occ=d['occ']; h=int(d['homo'])
    lab=np.array([a[0] for a in mol.ao_labels(fmt=False)])
    def mull(Pm): return np.array([ (Pm@S)[lab==a].trace() if False else np.sum(np.diag(Pm@S)[lab==a]) for a in range(mol.natm)])
    ch=C[:,h]; cl=C[:,h+1]
    qh=mull(np.outer(ch,ch)); ql=mull(np.outer(cl,cl))
    P=2*C[:,occ]@C[:,occ].T; q0=mol.atom_charges()-mull(P)
    Co=C[:,occ]; Cv=C[:,~occ][:, :d['X'].shape[2]]
    X=d['X'][0]; T=np.sqrt(2)*Co@X@Cv.T; qt=mull(0.5*(T+T.T))
    dq=mull(Cv@(X.T@X)@Cv.T - Co@(X@X.T)@Co.T)
    return dict(C=C,h=h,qh=qh,ql=ql,q0=q0,qt=qt,dq=dq,xyz=mol.atom_coords()*BOHR,nao=mol.nao,n=rec['n_rings'],atoms=atoms)
M={m:mono(m) for m in range(len(mols))}
def coul(qa,xa,qb,xb):
    r=np.linalg.norm(xa[:,None]-xb[None],axis=-1)/BOHR
    return float(qa@(1/r)@qb)*27.211386*1000  # meV
F={}
for p in pairs:
    i,j=p['i'],p['j']; A,B=M[i],M[j]
    mol=gto.M(atom=A['atoms']+B['atoms'],basis='6-31g',unit='Angstrom',verbose=0)
    S=mol.intor('int1e_ovlp')[:A['nao'],A['nao']:]
    ha,la,hb,lb=A['C'][:,A['h']],A['C'][:,A['h']+1],B['C'][:,B['h']],B['C'][:,B['h']+1]
    f=dict(Shh=ha@S@hb,Sll=la@S@lb,Shl=ha@S@lb,Slh=la@S@hb,
      Jc=coul(A['qt'],A['xyz'],B['qt'],B['xyz']),
      Vhe_AB=-coul(A['qh'],A['xyz'],B['ql'],B['xyz']), Vhe_BA=-coul(B['qh'],B['xyz'],A['ql'],A['xyz']),
      Vq_AB=coul(A['qh'],A['xyz'],B['q0'],B['xyz'])-coul(A['q0'],A['xyz'],B['ql'],B['xyz']),
      Vq_BA=coul(B['qh'],B['xyz'],A['q0'],A['xyz'])-coul(B['q0'],B['xyz'],A['ql'],A['xyz']),
      shA=coul(A['dq'],A['xyz'],B['q0'],B['xyz']), shB=coul(B['dq'],B['xyz'],A['q0'],A['xyz']),
      nA=A['n'],nB=B['n'],kind=kind(p),dall=p['dall'],dcom=p['dcom'])
    F[(i,j)]=f
pickle.dump(F,open('/home/user/work/code/feats.pkl','wb'))
print('done',len(F))
