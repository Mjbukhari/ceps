import sys; sys.path.insert(0,'/home/user/y6s')
import numpy as np, gemmi, itertools, json
from trunc import truncate
b=gemmi.cif.read('/home/user/y6cif/y6.cif').sole_block()
cell=gemmi.make_small_structure_from_block(b).cell
A=np.array(cell.orth.mat.tolist()); Ai=np.linalg.inv(A)
asym=np.load('/home/user/y6cif/asym.npy',allow_pickle=True)
base=[]
for k,m in enumerate(asym):
    S,X,_=truncate(m['S'],np.array(m['X']))
    f=X@Ai.T
    for op,sgn in (("x",1),("-x",-1)):
        g=sgn*f; c=g[[i for i,s in enumerate(S) if s!='H']].mean(0); g=g-np.floor(c)
        base.append(dict(type=k, op=op, S=list(S), F=g))
print(len(base),"molecules per cell")
heavy=lambda S: np.array([s!='H' for s in S])
pairs=[]
for i,mi in enumerate(base):
    Xi=mi['F']@A.T; hi=heavy(mi['S'])
    for j,mj in enumerate(base):
        for T in itertools.product(range(-2,3),repeat=3):
            if j==i and T==(0,0,0): continue
            Xj=(mj['F']+np.array(T))@A.T; hj=heavy(mj['S'])
            d=np.linalg.norm(Xi[hi][:,None]-Xj[hj][None],axis=2).min()
            if d<5.0:
                com=np.linalg.norm(Xi[hi].mean(0)-Xj[hj].mean(0))
                pairs.append((i,j,T,round(float(d),2),round(float(com),2)))
uniq={}
for i,j,T,d,com in pairs:
    key=(tuple(sorted((base[i]['type'],base[j]['type']))),d,com)
    uniq.setdefault(key,(i,j,T))
print(len(pairs),"contacts (<5 A heavy-heavy) from the 4 cell molecules;", len(uniq),"unique")
for k in sorted(uniq,key=lambda k:k[1]): print(k, uniq[k])
json.dump(dict(A=A.tolist(), base=[dict(type=m['type'],op=m['op'],S=m['S'],F=m['F'].tolist()) for m in base],
               unique=[dict(types=list(k[0]),mind=k[1],com=k[2],i=v[0],j=v[1],T=list(v[2])) for k,v in sorted(uniq.items(),key=lambda kv:kv[0][1])]),
          open('/home/user/y6cif/crystal_dimers.json','w'))
