import json, numpy as np, sys
sys.path.insert(0,'/home/user/y6fig/cheap'); from mapping import map_to_ref
from pyscf import gto
from scipy.spatial.distance import cdist
H2MEV=27211.386; A2B=1/0.529177
ref=np.load('/home/user/y6fig/cheap/ref_mol1.npz'); S0=list(ref['heavy_sym']); X0=ref['heavy_xyz']; q=[ref['q1'],ref['q2']]
P=json.load(open('/mnt/project-files/y6-kaggle/y6-ceps-pairs-v2/pairs.json')); MI=P['molecule_info']
base=lambda m:int(MI[str(m)].get('same_as',m))
def heavy(m):
    a=P['molecules'][str(m)]; return [s for s,_ in a if s!='H'], np.array([x for s,x in a if s!='H'])
place={m:heavy(m)[1][map_to_ref(S0,X0,*heavy(m))[1]] for m in list(range(1,5))+list(range(11,21))}
# phase of each base monomer state vs the reference charges
sgn={}
for m in range(1,5):
    d=np.load(f'/mnt/project-files/y6-results/mono/mol_0000{m}.npz'); at=json.loads(str(d['atoms']))
    mol=gto.M(atom=[(s,tuple(x)) for s,x in at],basis='6-31g',verbose=0); r=mol.intor('int1e_r')
    C=d['C']; o=d['occ']
    for k in range(2):
        T=C[:,o]@d['X'][k].astype(float)@C[:,~o].T; mu=-np.einsum('xij,ij->x',r,T+T.T)
        muq=q[k]@(place[m]*A2B); sgn[m,k]=np.sign(mu@muq)
    print('mol',m,'phase',sgn[m,0],sgn[m,1],' S1 %.3f eV'%(d['E'][0]*27.2114))
blk=json.load(open('/mnt/project-files/y6-results/diab/diab_blocks.json'))
rows=[]
print('\npair  coupling   TrESP   TDDFT   diff (meV)')
for c in sorted(blk):
    b=blk[c]; pr=P['pairs'][c]; kept=b['kept']; H=np.array(b['H']); ix={n:i for i,n in enumerate(kept)}
    A,B=pr['mol_a'],pr['mol_b']; Di=1/(cdist(place[A],place[B])*A2B)
    for a in (0,1):
        for bb in (0,1):
            na,nb=f'LE_A{a+1}',f'LE_B{bb+1}'
            if na not in ix or nb not in ix: continue
            jt=H[ix[na],ix[nb]]*sgn[base(A),a]*sgn[base(B),bb]; jq=q[a]@Di@q[bb]*H2MEV
            rows.append((c,a,bb,jq,jt,pr['min_heavy_dist'],min(b['cap'][:4])))
            print(f'{c}  J{a+1}{bb+1}   {jq:7.1f} {jt:7.1f} {jt-jq:7.1f}')
R=np.array([[r[3],r[4]] for r in rows]); d=R[:,1]-R[:,0]
print(f'\n{len(rows)} couplings: TrESP vs TDDFT rms diff {np.sqrt((d**2).mean()):.1f} meV, mean |TDDFT| {np.abs(R[:,1]).mean():.1f} meV, corr {np.corrcoef(R.T)[0,1]:.3f}')
J1=[r for r in rows if r[1]==0 and r[2]==0]; print('S1-S1 only: rms diff %.1f meV over %d pairs'%(np.sqrt(np.mean([(r[4]-r[3])**2 for r in J1])),len(J1)))
json.dump([list(map(lambda x: x if isinstance(x,str) else float(x),r)) for r in rows],open('/home/user/y6fig/cheap/coupling_rows.json','w'))
# site energies: diabatic LE vs isolated monomer
print('\nsite energy shift in the pair (diabatic LE1 minus isolated S1, meV):')
for c in sorted(blk):
    b=blk[c]; pr=P['pairs'][c]; H=np.array(b['H']); ix={n:i for i,n in enumerate(b['kept'])}
    e=[np.load(f'/mnt/project-files/y6-results/mono/mol_0000{base(m)}.npz')['E'][0]*H2MEV for m in (pr['mol_a'],pr['mol_b'])]
    print(c, ' A %+.0f  B %+.0f'%(H[ix['LE_A1'],ix['LE_A1']]-e[0], H[ix['LE_B1'],ix['LE_B1']]-e[1]), ' CT:', {k:round(H[ix[k],ix[k]]) for k in ('CT_A->B','CT_B->A') if k in ix})
