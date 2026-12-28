import sys, os, re, numpy as np, pickle
root=sys.argv[1]; mols={}; shifts=set()
for d in sorted(os.listdir(root)):
    m=re.match(r'Dimer(\d+)_M(\d+)_M(\d+)$',d)
    if not m: continue
    k,a,b=map(int,m.groups())
    for sub,mi in (('m1',a),('m2',b)):
        L=open(os.path.join(root,d,sub,'geometry.xyz')).read().split('\n')
        at=[l.split() for l in L if len(l.split())==4 and not l.startswith('#')]
        xyz=np.array([[float(v) for v in x[1:]] for x in at])
        if mi in mols:
            dd=(xyz-mols[mi][1]).mean(0); shifts.add(tuple(np.round(dd,2)))
        else: mols[mi]=([x[0] for x in at],xyz)
print(sorted(shifts)[:30], len(shifts))
syms={tuple(v[0]) for v in mols.values()}; print('distinct atom orders',len(syms), len(list(syms)[0]))
def kab(A,B):
    A=A-A.mean(0);B=B-B.mean(0);U,_,Vt=np.linalg.svd(B.T@A);D=np.diag([1,1,np.sign(np.linalg.det(U@Vt))]);R=U@D@Vt
    return np.sqrt(((A@R.T-B)**2).sum(1).mean())
ref=mols[1][1]; r=[kab(ref,mols[m][1]) for m in sorted(mols)]
print('rms to M1', np.min(r), np.median(r), np.max(r))
allx=np.vstack([v[1] for v in mols.values()]); print('coord range', allx.min(0), allx.max(0))
