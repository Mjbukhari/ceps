"""Hole-electron channel mixing correction for CT energies, film route (rigidly placed reference mol 1).
dE = lowest eigenvalue of the 3x3 orbital-channel CT block minus its HOMO->LUMO diagonal.
Channel (i,a): hole in donor HOMO-i, electron in acceptor LUMO+a. Couplings: same hole: F_ab - (ii|ab)_CAM,
same electron: -F_ij - (ij|aa)_CAM, with F from orbital energies + partner ground-state ESP potential (point charges)."""
import numpy as np, json, sys
from pyscf import gto
from scipy.special import erf
from scipy.spatial.distance import cdist
sys.path.insert(0,'/home/user/cheap'); import place as PL
H2MEV=27211.386; A2B=1/0.529177; ALPHA,BETA,OMEGA=0.19,0.46,0.10; NCH=3
RC=np.load('/home/user/cheap/ref_atom_charges.npz'); Q0=RC['q0']
REF=np.load('/mnt/project-files/y6-results/mono/mol_00001.npz'); EPS=REF['mo_energy']*H2MEV
def ref_tq(C):
    mol=gto.M(atom=PL.REF_ATOMS,basis='6-31g',verbose=0); S=mol.intor('int1e_ovlp'); lab=np.array([a for a,*_ in mol.ao_labels(fmt=False)])
    tq=lambda c1,c2: np.bincount(lab,0.5*(c1*(S@c2)+c2*(S@c1)),mol.natm)
    h=PL.H; occ=[h-i for i in range(NCH)]; vir=[h+1+a for a in range(NCH)]
    QO=np.array([[tq(C[:,p],C[:,q]) for q in occ] for p in occ]); QV=np.array([[tq(C[:,p],C[:,q]) for q in vir] for p in vir])
    return QO,QV,np.array([EPS[p] for p in occ]),np.array([EPS[p] for p in vir])
QO,QV,EO,EV=ref_tq(PL.C0)          # (3,3,85) transition charges, orbital energies (meV)
def delta(xd,xa,EO=EO,EV=EV):
    """xd: donor (hole) placed atoms (85,3) Angstrom, xa: acceptor (electron)."""
    r=cdist(xd,xa)*A2B; Kb=1/r; Ks=ALPHA/r+BETA*erf(OMEGA*r)/r
    phiD=Kb@Q0*H2MEV        # potential of acceptor's ground state at donor atoms (meV per unit charge... Q0 includes sign)
    phiA=Kb.T@Q0*H2MEV
    Fo=np.diag(EO)-np.einsum('pqn,n->pq',QO,phiD); Fv=np.diag(EV)-np.einsum('pqn,n->pq',QV,phiA)
    KQV=np.einsum('mn,abn->mab',Ks,QV)               # (85_D, 3,3)
    W=np.einsum('ijm,mab->ijab',QO,KQV)*H2MEV        # (ij|ab)_CAM
    n=NCH*NCH; Hc=np.zeros((n,n))
    for x in range(n):
        i,a=divmod(x,NCH)
        for y in range(n):
            j,b=divmod(y,NCH)
            v=0.0
            if i==j: v+=Fv[a,b]
            if a==b: v-=Fo[j,i]
            v-=W[i,j,a,b]
            Hc[x,y]=v
    Hc=.5*(Hc+Hc.T); w=np.linalg.eigvalsh(Hc); return w[0]-Hc[0,0], Hc[0,0]
if __name__=='__main__' and sys.argv[1]=='crystal':
    import calib
    P=calib.P; blk=json.load(open('/mnt/project-files/y6-results/diab/diab_blocks.json'))
    QH,QL=RC['qh'],RC['ql']; EH,EL=EPS[PL.H],EPS[PL.H+1]
    rows=[]
    for c in sorted(blk):
        b=blk[c]; pr=P['pairs'][c]; Hb=np.array(b['H']); ix={n:i for i,n in enumerate(b['kept'])}
        xa=np.array([x for _,x in calib.placed(int(pr['mol_a']))[0]]); xb=np.array([x for _,x in calib.placed(int(pr['mol_b']))[0]])
        r=cdist(xa,xb)*A2B; Kb=1/r; Ks=ALPHA/r+BETA*erf(OMEGA*r)/r
        for nm,(X1,X2,KK,KKs) in (('CT_A->B',(xa,xb,Kb,Ks)),('CT_B->A',(xb,xa,Kb.T,Ks.T))):
            if nm not in ix: continue
            env=(QH@(KK@Q0))*H2MEV-(QL@(KK.T@Q0))*H2MEV; v=(QH@KKs@QL)*H2MEV
            md,ma=(pr['mol_a'],pr['mol_b']) if nm=='CT_A->B' else (pr['mol_b'],pr['mol_a'])
            ed=np.load(f"/mnt/project-files/y6-results/mono/mol_0000{calib.base(int(md))}.npz")['mo_energy']*H2MEV
            ea=np.load(f"/mnt/project-files/y6-results/mono/mol_0000{calib.base(int(ma))}.npz")['mo_energy']*H2MEV
            h=PL.H; eo=np.array([ed[h-i] for i in range(NCH)]); ev=np.array([ea[h+1+a] for a in range(NCH)])
            base=ev[0]-eo[0]+env-v; d,_=delta(X1,X2,eo,ev)
            rows.append(dict(pair=c,ct=nm,tddft=Hb[ix[nm],ix[nm]],base=base,dch=d))
            print(f"{c} {nm}: TDDFT {rows[-1]['tddft']:.0f}  film-route base {base:.0f}  channel correction {d:.0f}",flush=True)
    json.dump(rows,open('/home/user/cheap/film_channels_crystal.json','w'),indent=1)
    y=np.array([r['tddft'] for r in rows]); pc=[r['pair'] for r in rows]
    for lab,x in (('base',np.array([r['base'] for r in rows])),('base+channel',np.array([r['base']+r['dch'] for r in rows]))):
        e=[]
        for k in range(len(y)):
            m=np.array([p!=pc[k] for p in pc]); e.append(y[k]-x[k]-np.mean(y[m]-x[m]))
        e=np.array(e); print(f'{lab}: offset {np.mean(y-x):.0f}, leave-one-pair-out rms {np.sqrt(np.mean(e**2)):.0f}, max {np.abs(e).max():.0f} meV')
