import numpy as np, json, sys
from scipy.spatial.distance import cdist
from scipy.special import erf
sys.path.insert(0,'/home/user/cheap'); import calib, place as PL, film_channels as FC
H2MEV,A2B=FC.H2MEV,FC.A2B; Q0=FC.Q0
TH_REF=np.arccos(np.sqrt(0.298))
CAMF={1:(0.298,265.),3:(0.417,228.)}       # CAM own LUMO end-1 fraction, L+1 - L split
def rot_QV(phi):
    """virtual transition charges after rotating (L,L+1) by phi: L'=cos L + sin L1, L1'=-sin L + cos L1; L+2 unchanged."""
    U=np.eye(3); U[0,0]=np.cos(phi); U[0,1]=np.sin(phi); U[1,0]=-np.sin(phi); U[1,1]=np.cos(phi)
    return np.einsum('pa,qb,abn->pqn',U,U,FC.QV)
def lam(xd,xa,EO,EV,QV_a):
    r=cdist(xd,xa)*A2B; Kb=1/r; Ks=FC.ALPHA/r+FC.BETA*erf(FC.OMEGA*r)/r
    phiD=Kb@Q0*H2MEV; phiA=Kb.T@Q0*H2MEV
    Fo=np.diag(EO)-np.einsum('pqn,n->pq',FC.QO,phiD); Fv=np.diag(EV)-np.einsum('pqn,n->pq',QV_a,phiA)
    W=np.einsum('ijm,mn,abn->ijab',FC.QO,Ks,QV_a)*H2MEV; n=9; Hc=np.zeros((n,n))
    for x in range(n):
        i,a=divmod(x,3)
        for y in range(n):
            j,b=divmod(y,3); v=(Fv[a,b] if i==j else 0)-(Fo[j,i] if a==b else 0)-W[i,j,a,b]; Hc[x,y]=v
    Hc=.5*(Hc+Hc.T); return np.linalg.eigvalsh(Hc)[0]
P=calib.P; blk=json.load(open('/mnt/project-files/y6-results/diab/diab_blocks.json')); rows=[]
for c in sorted(blk):
    b=blk[c]; pr=P['pairs'][c]; Hb=np.array(b['H']); ix={n:i for i,n in enumerate(b['kept'])}
    X={k:np.array([x for _,x in calib.placed(int(pr[k]))[0]]) for k in ('mol_a','mol_b')}
    for nm in ('CT_A->B','CT_B->A'):
        if nm not in ix: continue
        kd,ka=('mol_a','mol_b') if nm=='CT_A->B' else ('mol_b','mol_a')
        md,ma=calib.base(int(pr[kd])),calib.base(int(pr[ka]))
        ed=np.load(f"/mnt/project-files/y6-results/mono/mol_0000{md}.npz")['mo_energy']*H2MEV; ea=np.load(f"/mnt/project-files/y6-results/mono/mol_0000{ma}.npz")['mo_energy']*H2MEV
        h=PL.H; eo=np.array([ed[h-i] for i in range(3)]); ev=np.array([ea[h+1+i] for i in range(3)])
        fam=CAMF[1 if ma in (1,2) else 3]; phi=np.arccos(np.sqrt(fam[0]))-TH_REF
        l_ref=lam(X[kd],X[ka],eo,ev,FC.QV); l_end=lam(X[kd],X[ka],eo,ev,rot_QV(phi))
        rows.append((c,nm,Hb[ix[nm],ix[nm]],l_ref,l_end)); print(c,nm,'TDDFT %.0f  placed-ref %.0f  with own end balance %.0f'%rows[-1][2:],flush=True)
y=np.array([r[2] for r in rows]); pc=[r[0] for r in rows]
for k,lab in ((3,'placed reference orbitals'),(4,'own end balance')):
    x=np.array([r[k] for r in rows]); e=[]
    for q in range(len(y)):
        m=np.array([p!=pc[q] for p in pc]); e.append(y[q]-x[q]-np.mean(y[m]-x[m]))
    e=np.array(e); print(f'{lab}: offset {np.mean(y-x):.0f}, held-out rms {np.sqrt(np.mean(e**2)):.0f}, max {np.abs(e).max():.0f}')
