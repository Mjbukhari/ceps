"""CT configuration energy of each crystal pair from its own dimer TDDFT data:
E_conf = <L_acc|F_dimer|L_acc> - <H_don|F_dimer|H_don> - (hh|K_CAM|ll), with ESP-fitted orbital charges for the Coulomb term."""
import json, glob, numpy as np
from pyscf import gto
from scipy.special import erf
from scipy.spatial.distance import cdist
H2MEV=27211.386; ALPHA,BETA,OMEGA=0.19,0.46,0.10
P=json.load(open('/mnt/project-files/y6-kaggle/y6-ceps-pairs-v2/pairs.json')); MI=P['molecule_info']
base=lambda m:int(MI[str(m)].get('same_as',m))
def fib(n):
    i=np.arange(n)+.5; ph=np.arccos(1-2*i/n); th=np.pi*(1+5**.5)*i
    return np.c_[np.cos(th)*np.sin(ph),np.sin(th)*np.sin(ph),np.cos(ph)]
vdw={'H':1.2,'C':1.7,'N':1.55,'O':1.52,'F':1.47,'S':1.8}
def esp_charges(mol,Dm,total):
    R=mol.atom_coords(); rad=np.array([vdw[mol.atom_symbol(i)] for i in range(mol.natm)])/0.529177; pts=[]
    for sc in (1.4,1.6,1.8,2.0):
        for a in range(len(R)):
            p=R[a]+sc*rad[a]*fib(30); p=p[(cdist(p,R)>=sc*rad[None,:]-1e-6).all(1)]; pts.append(p)
    pts=np.vstack(pts); V=np.zeros(len(pts))
    for i0 in range(0,len(pts),2000):
        V[i0:i0+2000]=-np.einsum('gij,ij->g',mol.intor('int1e_grids',grids=pts[i0:i0+2000]),Dm)
    A=1/cdist(pts,R); M=np.block([[A.T@A,np.ones((len(R),1))],[np.ones((1,len(R))),np.zeros((1,1))]])
    return np.linalg.solve(M,np.r_[A.T@V,-total])[:-1]   # electron density -> charges sum to -total? (density of one electron gives -1)
mono={}
for m in range(1,5):
    d=np.load(f'/mnt/project-files/y6-results/mono/mol_0000{m}.npz'); at=json.loads(str(d['atoms']))
    mol=gto.M(atom=[(s,tuple(x)) for s,x in at],basis='6-31g',verbose=0); C=d['C']; h=int(d['occ'].sum()-1)
    qh=-esp_charges(mol,np.outer(C[:,h],C[:,h]),1.0); ql=-esp_charges(mol,np.outer(C[:,h+1],C[:,h+1]),1.0)  # populations (sum +1)
    mono[m]=dict(C=C,h=h,qh=qh,ql=ql,eH=d['mo_energy'][h]*H2MEV,eL=d['mo_energy'][h+1]*H2MEV)
    print('mol',m,'ESP orbital charges sum',round(qh.sum(),3),round(ql.sum(),3),flush=True)
blk=json.load(open('/mnt/project-files/y6-results/diab/diab_blocks.json'))
rows=[]
for c in sorted(blk):
    b=blk[c]; pr=P['pairs'][c]; H=np.array(b['H']); ix={n:i for i,n in enumerate(b['kept'])}
    f=glob.glob(f'/mnt/project-files/y6-results/*/results/dimers/dimer_{c}.npz')[0]; dd=np.load(f); at=json.loads(str(dd['atoms']))
    mol=gto.M(atom=[(s,tuple(x)) for s,x in at],basis='6-31g',verbose=0); S=mol.intor('int1e_ovlp')
    Cd=dd['C']; F=S@Cd@np.diag(dd['mo_energy'])@Cd.T@S      # dimer Fock (AO) from its own SCF
    na=mol.nao//2; X=mol.atom_coords(); nat=len(X)//2
    A,B=mono[base(pr['mol_a'])],mono[base(pr['mol_b'])]
    def emb(Cm,side): v=np.zeros(mol.nao); v[(0 if side=='A' else na):(na if side=='A' else 2*na)]=Cm; return v
    r=cdist(X[:nat],X[nat:]); K=ALPHA/r+BETA*erf(OMEGA*r)/r
    for nm,(D,Acc,ds,as_,KK) in (('CT_A->B',(A,B,'A','B',K)),('CT_B->A',(B,A,'B','A',K.T))):
        if nm not in ix: continue
        hv=emb(D['C'][:,D['h']],ds); lv=emb(Acc['C'][:,Acc['h']+1],as_)
        FHH=hv@F@hv/(hv@S@hv); FLL=lv@F@lv/(lv@S@lv)
        veh=(D['qh']@KK@Acc['ql'])*H2MEV
        Econf=(FLL-FHH)*H2MEV-veh
        rows.append(dict(pair=c,ct=nm,tddft=H[ix[nm],ix[nm]],Econf=Econf,dFH=FHH*H2MEV-D['eH'],dFL=FLL*H2MEV-Acc['eL'],veh_esp=veh,cap=b['cap'][4 if nm=='CT_A->B' else 5]))
        print(f"{c} {nm}: TDDFT {rows[-1]['tddft']:6.0f}  configuration {Econf:6.0f}  diff {rows[-1]['tddft']-Econf:5.0f}  (HOMO shift {rows[-1]['dFH']:+.0f}, LUMO shift {rows[-1]['dFL']:+.0f}, e-h {veh:.0f})  captured {rows[-1]['cap']:.2f}",flush=True)
json.dump(rows,open('/home/user/cheap/ct_exact.json','w'),indent=1)
d=np.array([r['tddft']-r['Econf'] for r in rows]); cap=np.array([r['cap'] for r in rows])
print('TDDFT minus configuration energy: mean %.0f, spread %.0f meV; corr with captured weight %.2f'%(d.mean(),d.std(),np.corrcoef(d,cap)[0,1]))
