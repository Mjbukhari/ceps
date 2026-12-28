import json, numpy as np, sys
sys.path.insert(0,'/home/user/cheap'); from mapping import map_to_ref
from scipy.spatial.distance import cdist
H2MEV=27211.386; A2B=1/0.529177
ref=np.load('/home/user/cheap/ref_mol1.npz'); S0=list(ref['heavy_sym']); X0=ref['heavy_xyz']
P=json.load(open('/mnt/project-files/y6-kaggle/y6-ceps-pairs-v2/pairs.json')); MI=P['molecule_info']
base=lambda m:int(MI[str(m)].get('same_as',m))
def heavy(m):
    a=P['molecules'][str(m)]; return [s for s,_ in a if s!='H'], np.array([x for s,x in a if s!='H'])
place={m:heavy(m)[1][map_to_ref(S0,X0,*heavy(m))[1]] for m in list(range(1,5))+list(range(11,21))}
mono={m:np.load(f'/mnt/project-files/y6-results/mono/mol_0000{m}.npz') for m in range(1,5)}
eps={m:(mono[m]['mo_energy'][mono[m]['occ'].sum()-1]*H2MEV, mono[m]['mo_energy'][mono[m]['occ'].sum()]*H2MEV) for m in mono}
print('HOMO/LUMO (eV):',{m:(round(a/1000,3),round(b/1000,3)) for m,(a,b) in eps.items()})
blk=json.load(open('/mnt/project-files/y6-results/diab/diab_blocks.json'))
D=[]
for c in sorted(blk):
    b=blk[c]; pr=P['pairs'][c]; A,B=pr['mol_a'],pr['mol_b']; H=np.array(b['H']); ix={n:i for i,n in enumerate(b['kept'])}
    Di=1/(cdist(place[A],place[B])*A2B)
    for nm,(d,a) in (('CT_A->B',(A,B)),('CT_B->A',(B,A))):
        if nm not in ix: continue
        Dm=Di if d==A else Di.T
        veh=-(ref['qh']@Dm@ref['ql'])*H2MEV; gap=eps[base(a)][1]-eps[base(d)][0]
        D.append((c,nm,H[ix[nm],ix[nm]],veh,gap,b['cap'][4 if nm=='CT_A->B' else 5]))
for r in D: print(f'{r[0]} {r[1]}: TDDFT CT {r[2]:7.0f}  e-h {r[3]:6.0f}  gap(LUMO acc - HOMO don) {r[4]:6.0f}  captured {r[5]:.2f}')
y=np.array([r[2] for r in D]); X=np.c_[np.ones(len(D)),np.array([r[3]+r[4] for r in D])]
# model E_CT = c0 + (gap + V_eh): one free constant (slope fixed to 1), and the 2-parameter version
pc=[r[0] for r in D]; err={1:[],2:[]}
for k in range(len(y)):
    m=np.array([p!=pc[k] for p in pc])
    c0=np.mean(y[m]-X[m,1]); err[1].append(y[k]-c0-X[k,1])
    w=np.linalg.lstsq(X[m],y[m],rcond=None)[0]; err[2].append(y[k]-X[k]@w)
print('CT energy, leave one pair out: constant only rms %.0f meV (max %.0f); constant+slope rms %.0f meV (max %.0f)'%(np.sqrt(np.mean(np.square(err[1]))),np.max(np.abs(err[1])),np.sqrt(np.mean(np.square(err[2]))),np.max(np.abs(err[2]))))
print('spread of TDDFT CT energies: %.0f meV rms'%np.std(y))
