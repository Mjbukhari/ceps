"""Second-order downfolding of the HOMO->LUMO CT configuration onto configurations outside the 6-state model:
LE configs on the donor (h_D->v_D, v != LUMO) coupled by electron transfer t(v_D,l_A), and LE configs on the
acceptor (o_A->l_A, o != HOMO) coupled by hole transfer t(h_D,o_A). Transfer integrals from the dimer Fock (exact)
or from the Wolfsberg-Helmholz overlap estimate (cheap, uses only monomer orbitals + overlap)."""
import json, glob, numpy as np, sys
from pyscf import gto
H2MEV=27211.386; NV=int(sys.argv[1]) if len(sys.argv)>1 else 30; EB=float(sys.argv[2]) if len(sys.argv)>2 else 900.
P=json.load(open('/mnt/project-files/y6-kaggle/y6-ceps-pairs-v2/pairs.json')); MI=P['molecule_info']
base=lambda m:int(MI[str(m)].get('same_as',m))
mono={m:dict(np.load(f'/mnt/project-files/y6-results/mono/mol_0000{m}.npz')) for m in range(1,5)}
ex={(r['pair'],r['ct']):r for r in json.load(open('/home/user/cheap/ct_exact.json'))}
out=[]
for (c,nm),r in sorted(ex.items()):
    f=glob.glob(f'/mnt/project-files/y6-results/*/results/dimers/dimer_{c}.npz')[0]; dd=np.load(f); at=json.loads(str(dd['atoms']))
    mol=gto.M(atom=[(s,tuple(x)) for s,x in at],basis='6-31g',verbose=0); S=mol.intor('int1e_ovlp'); na=mol.nao//2
    F=S@dd['C']@np.diag(dd['mo_energy'])@dd['C'].T@S
    pr=P['pairs'][c]; MA,MB=mono[base(pr['mol_a'])],mono[base(pr['mol_b'])]
    D,A,ds=(MA,MB,0) if nm=='CT_A->B' else (MB,MA,1)
    def emb(M,side): Cm=np.zeros((mol.nao,M['C'].shape[1])); Cm[side*na:(side+1)*na]=M['C']; return Cm
    CD,CA=emb(D,ds),emb(A,1-ds); h=int(D['occ'].sum()-1)
    SDA=CD.T@S@CA; FDA=CD.T@F@CA; fD=np.einsum('pi,pq,qi->i',CD,F,CD); fA=np.einsum('pi,pq,qi->i',CA,F,CA)
    eD=D['mo_energy']*H2MEV; eA=A['mo_energy']*H2MEV
    def t_exact(i,j): return (FDA[i,j]-SDA[i,j]*(fD[i]+fA[j])/2)/(1-SDA[i,j]**2)*H2MEV
    def t_wh(i,j): return 0.5*1.75*SDA[i,j]*(eD[i]+eA[j]) - SDA[i,j]*(eD[i]+eA[j])/2   # WH minus overlap part
    res={}
    for lab,tf in (('exact',t_exact),('wh',t_wh)):
        E_ct=r['Econf']; d1=0; d2=0
        for v in range(h+2,h+1+NV):        # donor LE configs h_D -> v_D (v above LUMO)
            den=(eD[v]-eD[h]-EB)-E_ct; d1+=tf(v,h+1)**2/den if den>50 else 0
        for o in range(h-NV+1,h):          # acceptor LE configs o_A -> l_A (o below HOMO)
            den=(eA[h+1]-eA[o]-EB)-E_ct; d2+=tf(h,o)**2/den if den>50 else 0
        res[lab]=-(d1+d2)
    relax=r['tddft']-r['Econf']; out.append((c,nm,relax,res['exact'],res['wh'],r['cap']))
    print(f"{c} {nm}: relaxation {relax:6.0f}  downfold exact {res['exact']:7.0f}  WH {res['wh']:7.0f}  cap {r['cap']:.2f}",flush=True)
a=np.array([o[2:] for o in out]); 
for k,lab in ((1,'exact'),(2,'wh')):
    x,y=a[:,k],a[:,0]; print(lab,'corr',np.corrcoef(x,y)[0,1].round(2), 'rms(y-x)',np.sqrt(np.mean((y-x)**2)).round(0))
