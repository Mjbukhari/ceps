import sys, os, re, numpy as np, pickle
root=sys.argv[1]; mols={}; pairs=[]
for d in os.listdir(root):
    m=re.match(r'Dimer(\d+)_M(\d+)_M(\d+)$',d)
    if not m: continue
    k,a,b=map(int,m.groups())
    for sub,mi in (('m1',a),('m2',b)):
        L=open(os.path.join(root,d,sub,'geometry.xyz')).read().split('\n')
        at=[l.split() for l in L if len(l.split())==4 and not l.startswith('#')]
        sym=[x[0] for x in at]; xyz=np.array([[float(v) for v in x[1:]] for x in at])
        if mi in mols:
            s0,x0=mols[mi]
            if s0!=sym or np.abs(x0-xyz).max()>1e-6: print('mismatch',mi,d,np.abs(x0-xyz).max() if s0==sym else 'sym')
        else: mols[mi]=(sym,xyz)
    pairs.append((k,a,b))
print(len(mols),len(pairs),min(mols),max(mols))
pickle.dump((mols,pairs),open(sys.argv[2],'wb'))
