"""Effective HOMO->LUMO CT energy from the 3x3 orbital-channel CT manifold of each crystal pair.
Channel (i,a): hole in D's orbital HOMO-i, electron in A's LUMO+a. Diagonal: configuration energy
(F_aa - F_ii - screened Coulomb). Off-diagonal between channels sharing the electron (hole) orbital:
-F_ii' + (ii'|aa)_scr  (F_aa' - (ii|aa')_scr). Mode 'exact' uses the dimer Fock; mode 'cheap' uses monomer
orbital energies, the partner's ground-state potential (point charges) for field terms and induced Fock couplings."""
import json, glob, numpy as np, sys
from pyscf import gto
from scipy.special import erf
from scipy.spatial.distance import cdist
H2MEV=27211.386; ALPHA,BETA,OMEGA=0.19,0.46,0.10; import os; NCH=int(os.environ.get("NCH","3"))
P=json.load(open('/mnt/project-files/y6-kaggle/y6-ceps-pairs-v2/pairs.json')); MI=P['molecule_info']
base=lambda m:int(MI[str(m)].get('same_as',m))
exec(open('/home/user/cheap/ct_model.py').read().split("blk=json.load")[0].split("Q={}")[0])
mono={}
for m in range(1,5):
    d=np.load(f'/mnt/project-files/y6-results/mono/mol_0000{m}.npz'); at=json.loads(str(d['atoms']))
    mol=gto.M(atom=[(s,tuple(x)) for s,x in at],basis='6-31g',verbose=0); S=mol.intor('int1e_ovlp')
    lab=np.array([a for a,*_ in mol.ao_labels(fmt=False)]); C=d['C']; h=int(d['occ'].sum()-1)
    tq=lambda c1,c2: np.bincount(lab,0.5*(c1*(S@c2)+c2*(S@c1)),mol.natm)     # Mulliken transition/density charges
    occs=[h-i for i in range(NCH)]; virs=[h+1+a for a in range(NCH)]
    qo={(p,q):tq(C[:,p],C[:,q]) for p in occs for q in occs}; qv={(p,q):tq(C[:,p],C[:,q]) for p in virs for q in virs}
    Dm=2*C[:,d['occ']]@C[:,d['occ']].T
    eps=d['mo_energy']*H2MEV
    if os.environ.get('HYB')=='1':
        e1=np.load('/mnt/project-files/y6-results/mono/mol_00001.npz')['mo_energy']*H2MEV; eps=eps.copy()
        for p in occs: eps[p]=d['mo_energy'][h]*H2MEV+(e1[p]-e1[h])
        for p in virs: eps[p]=d['mo_energy'][h+1]*H2MEV+(e1[p]-e1[h+1])
    mono[m]=dict(C=C,h=h,occs=occs,virs=virs,qo=qo,qv=qv,eps=eps,q0=None)
# ground-state ESP charges from ct_model (computed there as Q)
exec(open('/home/user/cheap/ct_model.py').read().split("blk=json.load")[0])
for m in range(1,5): mono[m]['q0']=Q[m]['q0']
blk=json.load(open('/mnt/project-files/y6-results/diab/diab_blocks.json'))
mode=sys.argv[1] if len(sys.argv)>1 else 'exact'
rows=[]
for c in sorted(blk):
    b=blk[c]; pr=P['pairs'][c]; Hb=np.array(b['H']); ix={n:i for i,n in enumerate(b['kept'])}
    f=glob.glob(f'/mnt/project-files/y6-results/*/results/dimers/dimer_{c}.npz')[0]; dd=np.load(f); at=json.loads(str(dd['atoms']))
    mol=gto.M(atom=[(s,tuple(x)) for s,x in at],basis='6-31g',verbose=0); Sd=mol.intor('int1e_ovlp')
    F=Sd@dd['C']@np.diag(dd['mo_energy'])@dd['C'].T@Sd*H2MEV; na=mol.nao//2
    X=mol.atom_coords(); nat=len(X)//2; r=cdist(X[:nat],X[nat:]); Kb=1/r; Ks=ALPHA/r+BETA*erf(OMEGA*r)/r
    MA,MB=mono[base(pr['mol_a'])],mono[base(pr['mol_b'])]
    for nm,(D,A,dside,KK,KKb) in (('CT_A->B',(MA,MB,0,Ks,Kb)),('CT_B->A',(MB,MA,1,Ks.T,Kb.T))):
        def emb(M,col,side): v=np.zeros(mol.nao); v[side*na:(side+1)*na]=M['C'][:,col]; return v
        ch=[(i,a) for i in range(NCH) for a in range(NCH)]; n=len(ch); Hc=np.zeros((n,n))
        phiA_on_D=KKb@A['q0']; phiD_on_A=KKb.T@D['q0']          # potentials (au) at D atoms from A, at A atoms from D
        def fock(M,p,q,side,phi):
            if mode=='exact':
                vp,vq=emb(M,p,side),emb(M,q,side); return vp@F@vq
            return (M['eps'][p] if p==q else 0.0) - (M['qo'] if p<=M['h'] else M['qv'])[(p,q)]@phi*H2MEV
        for x,(i,a) in enumerate(ch):
            for y,(j,b2) in enumerate(ch):
                if y<x: continue
                oi,oj=D['occs'][i],D['occs'][j]; va,vb=A['virs'][a],A['virs'][b2]
                if x==y:
                    Hc[x,x]=fock(A,va,va,1-dside,phiD_on_A)-fock(D,oi,oi,dside,phiA_on_D)-(D['qo'][(oi,oi)]@KK@A['qv'][(va,va)])*H2MEV
                elif a==b2:   # same electron orbital, hole moves
                    Hc[x,y]=-fock(D,oi,oj,dside,phiA_on_D)-(D['qo'][(oi,oj)]@KK@A['qv'][(va,va)])*H2MEV
                elif i==j:    # same hole orbital, electron moves
                    Hc[x,y]=fock(A,va,vb,1-dside,phiD_on_A)-(D['qo'][(oi,oi)]@KK@A['qv'][(va,vb)])*H2MEV
                Hc[y,x]=Hc[x,y]
        w=np.linalg.eigvalsh(Hc)
        rows.append(dict(pair=c,ct=nm,tddft=Hb[ix[nm],ix[nm]] if nm in ix else np.nan,base=Hc[0,0],eff=w[0],cap=b['cap'][4 if nm=='CT_A->B' else 5]))
        print(f"{c} {nm}: TDDFT {rows[-1]['tddft']:6.0f}  HOMO-LUMO config {Hc[0,0]:6.0f}  3x3 channel lowest {w[0]:6.0f}  captured {rows[-1]['cap']:.2f}",flush=True)
json.dump(rows,open(f'/home/user/cheap/ct_channels2_{mode}_n{NCH}_hyb{os.environ.get('HYB','0')}.json','w'),indent=1)
R=[r for r in rows if r['tddft']==r['tddft']]
y=np.array([r['tddft'] for r in R]); pc=[r['pair'] for r in R]
for key in ('base','eff'):
    x=np.array([r[key] for r in R]); e=[]
    for k in range(len(y)):
        m=np.array([p!=pc[k] for p in pc]); e.append(y[k]-x[k]-np.mean(y[m]-x[m]))
    e=np.array(e); print(f'{mode} {key}: offset {np.mean(y-x):.0f}, held-out rms {np.sqrt(np.mean(e**2)):.0f}, max {np.abs(e).max():.0f} meV')
