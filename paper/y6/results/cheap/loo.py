import json, numpy as np, glob
from pyscf import gto
P=json.load(open('/mnt/project-files/y6-kaggle/y6-ceps-pairs-v2/pairs.json')); MI=P['molecule_info']
base=lambda m:int(MI[str(m)].get('same_as',m))
mono={m:dict(np.load(f'/mnt/project-files/y6-results/mono/mol_0000{m}.npz')) for m in range(1,5)}
rows=json.load(open('/home/user/cheap/coupling_rows.json'))
# phases used in compare.py
sg={(1,0):1,(1,1):1,(2,0):-1,(2,1):1,(3,0):-1,(3,1):-1,(4,0):-1,(4,1):-1}
feat={}
for c in sorted(set(r[0] for r in rows)):
    f=glob.glob(f'/mnt/project-files/y6-results/*/results/dimers/dimer_{c}.npz')[0]; dim=np.load(f)
    at=json.loads(str(dim['atoms'])); mol=gto.M(atom=[(s,tuple(x)) for s,x in at],basis='6-31g',verbose=0)
    pr=P['pairs'][c]; A,B=mono[base(pr['mol_a'])],mono[base(pr['mol_b'])]; n=A['C'].shape[0]
    S=mol.intor('int1e_ovlp')[:n,n:]; h=A['occ'].sum()-1
    Shh=A['C'][:,h]@S@B['C'][:,h]; Sll=A['C'][:,h+1]@S@B['C'][:,h+1]
    # orbital phase -> transition-density phase of S1 on each molecule (HOMO->LUMO amplitude), aligned as in compare.py
    pa=np.sign(A['X'][0][h,0])*sg[base(pr['mol_a']),0]; pb=np.sign(B['X'][0][h,0])*sg[base(pr['mol_b']),0]
    feat[c]=dict(Shh=Shh,Sll=Sll,x=Shh*Sll*pa*pb)
    print(c,'S_HH %.4f  S_LL %.4f  signed product %.2e'%(Shh,Sll,feat[c]['x']))
J1=[r for r in rows if r[1]==0 and r[2]==0]
y=np.array([r[4]-r[3] for r in J1]); x=np.array([feat[r[0]]['x'] for r in J1]); cs=[r[0] for r in J1]
print('\nS1-S1 TDDFT minus TrESP:',dict(zip(cs,y.round(1))))
# leave one pair out: one-parameter fit delta = beta * x
err0=[];err1=[]
for k in range(len(y)):
    m=np.arange(len(y))!=k; b=(x[m]@y[m])/(x[m]@x[m]); err1.append(y[k]-b*x[k]); err0.append(y[k])
print('LOO rms: TrESP alone %.1f meV, with overlap correction %.1f meV; max %.1f -> %.1f'%(np.sqrt(np.mean(np.square(err0))),np.sqrt(np.mean(np.square(err1))),np.max(np.abs(err0)),np.max(np.abs(err1))))
print('beta on all 7: %.0f meV per unit'%((x@y)/(x@x)))
