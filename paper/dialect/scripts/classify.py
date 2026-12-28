import numpy as np, sys
d=sys.argv[1]; HA=27.211386e3  # meV
H=np.load(d+'/exciton_hamiltonian.npy')*HA
lab=[l.split() for l in open(d+'/exciton_basis.txt') if not l.startswith('#')]
typ=np.array([l[1] for l in lab]); a=np.array([int(l[2]) for l in lab]); b=np.array([int(l[3]) for l in lab])
n=len(lab); cats={}
for i in range(n):
  for j in range(i+1,n):
    v=abs(H[i,j])
    if typ[i]=='LE' and typ[j]=='LE':
      c='LE-LE same mol' if a[i]==a[j] else 'LE-LE (pair block, J)'
    elif typ[i]=='LE' or typ[j]=='LE':
      (l,c_)=(i,j) if typ[i]=='LE' else (j,i)
      c='LE-CT in pair block' if a[l] in (a[c_],b[c_]) else 'LE-CT 3-body (LE outside CT pair)'
    else:
      si={a[i],b[i]}; sj={a[j],b[j]}
      if si==sj: c='CT-CT same pair (A->B vs B->A)'
      elif si&sj: c='CT-CT different pairs, share 1 molecule'
      else: c='CT-CT different pairs, disjoint'
    cats.setdefault(c,[]).append(v)
for c,v in sorted(cats.items()):
  v=np.array(v); print(f'{c:42s} n={len(v):8d} nonzero={np.sum(v>1e-6):8d} max={v.max():9.3f} meV  >1meV={np.sum(v>1):6d}')
