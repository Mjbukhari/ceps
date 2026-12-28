import json, numpy as np, glob
from pyscf import gto
from scipy.special import erf
from scipy.spatial.distance import cdist
H2MEV=27211.386; A2B=1/0.529177; ALPHA,BETA,OMEGA=0.19,0.46,0.10
P=json.load(open('/mnt/project-files/y6-kaggle/y6-ceps-pairs-v2/pairs.json')); MI=P['molecule_info']
base=lambda m:int(MI[str(m)].get('same_as',m))
def fib(n):
    i=np.arange(n)+.5; ph=np.arccos(1-2*i/n); th=np.pi*(1+5**.5)*i
    return np.c_[np.cos(th)*np.sin(ph),np.sin(th)*np.sin(ph),np.cos(ph)]
vdw={'H':1.2,'C':1.7,'N':1.55,'O':1.52,'F':1.47,'S':1.8}
Q={}
for m in range(1,5):
    d=np.load(f'/mnt/project-files/y6-results/mono/mol_0000{m}.npz'); at=json.loads(str(d['atoms']))
    mol=gto.M(atom=[(s,tuple(x)) for s,x in at],basis='6-31g',verbose=0); R=mol.atom_coords()
    C=d['C']; o=d['occ']; Dm=2*C[:,o]@C[:,o].T
    rad=np.array([vdw[s] for s,_ in at])/0.529177; pts=[]
    for sc in (1.4,1.6,1.8,2.0):
        for a in range(len(R)):
            p=R[a]+sc*rad[a]*fib(30); p=p[(cdist(p,R)>=sc*rad[None,:]-1e-6).all(1)]; pts.append(p)
    pts=np.vstack(pts); V=np.zeros(len(pts))
    for i0 in range(0,len(pts),2000):
        ints=mol.intor('int1e_grids',grids=pts[i0:i0+2000]); V[i0:i0+2000]=-np.einsum('gij,ij->g',ints,Dm)
    V+=(mol.atom_charges()[None,:]/cdist(pts,R)).sum(1)
    A=1/cdist(pts,R); M=np.block([[A.T@A,np.ones((len(R),1))],[np.ones((1,len(R))),np.zeros((1,1))]])
    q0=np.linalg.solve(M,np.r_[A.T@V,0])[:-1]
    S=mol.intor('int1e_ovlp'); lab=np.array([a for a,*_ in mol.ao_labels(fmt=False)]); h=o.sum()-1
    pop=lambda c: np.bincount(lab,c*(S@c),len(R))
    Q[m]=dict(q0=q0,h=pop(C[:,h]),l=pop(C[:,h+1]),eH=d['mo_energy'][h],eL=d['mo_energy'][h+1])
    print(f'mol {m}: ESP fit err {np.linalg.norm(A@q0-V)/np.linalg.norm(V):.3f}, HOMO {Q[m]["eH"]*27.2114:.3f} LUMO {Q[m]["eL"]*27.2114:.3f} eV')
blk=json.load(open('/mnt/project-files/y6-results/diab/diab_blocks.json'))
rows=[]
for c in sorted(blk):
    b=blk[c]; pr=P['pairs'][c]; H=np.array(b['H']); ix={n:i for i,n in enumerate(b['kept'])}
    f=glob.glob(f'/mnt/project-files/y6-results/*/results/dimers/dimer_{c}.npz')[0]; at=json.loads(str(np.load(f)['atoms']))
    X=np.array([x for s,x in at])*A2B; na=len(X)//2; XA,XB=X[:na],X[na:]
    r=cdist(XA,XB); Kbare=1/r; Kscr=ALPHA/r+BETA*erf(OMEGA*r)/r
    mA,mB=Q[base(pr['mol_a'])],Q[base(pr['mol_b'])]
    phiA_atB=Kbare.T@mA['q0']; phiB_atA=Kbare@mB['q0']   # potential of each partner's ground state
    for nm,(D,Acc,phi_acc_on_don,phi_don_on_acc,K) in (('CT_A->B',(mA,mB,phiB_atA,phiA_atB,Kscr)),('CT_B->A',(mB,mA,phiA_atB,phiB_atA,Kscr.T))):
        if nm not in ix: continue
        cap=b['cap'][4 if nm=='CT_A->B' else 5]
        gap=(Acc['eL']-D['eH'])*H2MEV
        env=(D['h']@phi_acc_on_don - Acc['l']@phi_don_on_acc)*H2MEV     # hole feels acceptor field, electron feels donor field
        veh=(D['h']@K@Acc['l'])*H2MEV
        vbare=(D['h']@(Kbare if nm=='CT_A->B' else Kbare.T)@Acc['l'])*H2MEV
        rows.append(dict(pair=c,ct=nm,tddft=H[ix[nm],ix[nm]],gap=gap,env=env,veh=veh,vbare=vbare,cap=cap))
for r in rows: print(f"{r['pair']} {r['ct']}: TDDFT {r['tddft']:6.0f}  gap {r['gap']:6.0f}  env {r['env']:+5.0f}  e-h screened {r['veh']:5.0f} (bare {r['vbare']:5.0f})  model {r['gap']+r['env']-r['veh']:6.0f}  captured {r['cap']:.2f}")
y=np.array([r['tddft'] for r in rows]); pc=[r['pair'] for r in rows]
for name,x in (('old: gap - bare 1/r',np.array([r['gap']-r['vbare'] for r in rows])),
               ('new: gap + field - screened e-h (CAM-B3LYP)',np.array([r['gap']+r['env']-r['veh'] for r in rows]))):
    e=[]
    for k in range(len(y)):
        m=np.array([p!=pc[k] for p in pc]); e.append(y[k]-x[k]-np.mean(y[m]-x[m]))
    e=np.array(e); print(f'{name}: one constant, leave-one-pair-out rms {np.sqrt(np.mean(e**2)):.0f} meV, max {np.abs(e).max():.0f} meV, offset {np.mean(y-x):.0f} meV')
json.dump(rows,open('/home/user/cheap/ct_rows.json','w'),indent=1)
