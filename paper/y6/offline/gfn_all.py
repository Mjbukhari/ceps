"""GFN2-xTB frontier orbitals of every film molecule on the exact geometry used for the Unity TDDFT (film_mols.json)."""
import json, sys, numpy as np, os
from multiprocessing import Pool
os.environ['OMP_NUM_THREADS']='1'
from tblite.interface import Calculator
num={'H':1,'C':6,'N':7,'O':8,'F':9,'S':16}; A2B=1/0.529177
d=json.load(open('/home/user/y6off/inputs/film_mols.json')); S=d['sym']; Z=np.array([num[s] for s in S])
def one(m):
    X=np.array(d['xyz'][str(m)])*A2B
    try:
        c=Calculator('GFN2-xTB',Z,X); c.set('verbosity',0); r=c.singlepoint()
        e=r.get('orbital-energies')*27211.386; occ=r.get('orbital-occupations'); h=np.where(occ>1)[0][-1]
        q=r.get('charges')
        return m, e[h-2:h+4].tolist(), q.tolist()
    except Exception as ex:
        return m, None, None
if __name__=='__main__':
    with Pool(4) as p: res=p.map(one, range(4000), chunksize=20)
    E=np.full((4000,6),np.nan); Q=np.full((4000,85),np.nan)
    for m,e,q in res:
        if e is not None: E[m]=e; Q[m]=q
    np.savez('/home/user/y6off/gfn2_film4.npz',orb=E,charges=Q)
    print('done', np.isnan(E[:,0]).sum(),'failed')
