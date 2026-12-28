import sys, pickle, numpy as np, time
sys.path.insert(0,'/mnt/project-files/ceps-package/src')
from pyscf import lib; lib.num_threads(1)
from ceps.monomer import Monomer, rotate_monomer
from ceps.descriptors import monomer_properties, pair_descriptors
from multiprocessing import Pool
g=pickle.load(open('canon.pkl','rb')); t=pickle.load(open('truth.pkl','rb')); L=g['L']; M=g['mols']; sym=g['sym']
ref=Monomer.from_npz('ref_pentacene.npz')
com={i:M[i]['fit'].mean(0) for i in M}
def mono(i,shift=np.zeros(3)):
    return rotate_monomer(ref,[(str(s),tuple(x)) for s,x in zip(sym,M[i]['fit']+shift)])
props0=monomer_properties(ref)
def work(p):
    a,b=p; d=com[b]-com[a]; s=-L*np.round(d/L)
    A=mono(a); B=mono(b,s)
    pa=dict(props0); pb=dict(props0)
    for pp,m in ((pa,A),(pb,B)):
        pp['xyz']=np.array([x[1] for x in m.atoms]); 
    # Co/Cv change with rotation; recompute cheaply
    pa=monomer_properties(A); pb=monomer_properties(B)
    f=pair_descriptors(A,B,pa,pb)
    return {k:v for k,v in f.items() if not isinstance(v,str)}
if __name__=='__main__':
    t0=time.time(); P=t['P']
    with Pool(4) as pool: F=pool.map(work,P,chunksize=20)
    print('time',time.time()-t0, F[0].keys())
    pickle.dump(F,open('desc.pkl','wb'))
