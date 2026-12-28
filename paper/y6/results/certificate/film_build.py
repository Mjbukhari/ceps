import numpy as np, sys, os, itertools, json, time
os.environ.setdefault('OMP_NUM_THREADS','1')
sys.path.insert(0,'/home/user/cheap'); import place as PL; from mapping import map_to_ref
from calib import pair_feats
from multiprocessing import Pool
st=np.load('/mnt/project-files/y6-kaggle/y6-film-md/film_start.npz'); core=st['core']; Z=st['Z']
d=np.load('/mnt/project-files/y6-results/film_md_v2/film2_frame_0004ps.npz'); X=d['X'].astype(float); B=d['box']
ref=np.load('/home/user/cheap/ref_mol1.npz'); S0=list(ref['heavy_sym']); X0=ref['heavy_xyz']
C=X[:,core]; r,p=map_to_ref(S0,X0,list(Z[core]),C[0]); C=C[:,p]
com=C.mean(1); f=com@np.linalg.inv(B); shift=(np.floor(f)*-1)@B; Cw=C+shift[:,None,:]
imgs=np.array([np.array(t)@B for t in itertools.product([-1,0,1],repeat=3)])
pairs=np.load('/home/user/cheap/film4_pairs.npy')
PLC={}
def get(i,t):
    atoms,Cm,rms,det=PL.place(Cw[i]+t); return atoms,Cm,rms,det
def work(n):
    i,j,im=int(pairs[n,0]),int(pairs[n,1]),int(pairs[n,2])
    aA,CA,rA,_=get(i,0); aB,CB,rB,_=get(j,imgs[im])
    fe=pair_feats(aA,CA,aB,CB,Cw[i],Cw[j]+imgs[im])
    return n,fe,rA,rB
if __name__=='__main__':
    t=time.time(); out=[None]*len(pairs); rms=np.zeros((len(pairs),2))
    with Pool(4) as pool:
        for k,(n,fe,rA,rB) in enumerate(pool.imap_unordered(work,range(len(pairs)),chunksize=16)):
            out[n]=fe; rms[n]=[rA,rB]
            if k%1000==0: print(k,round(time.time()-t),flush=True)
    keys=sorted(out[0]); F=np.array([[o[k] for k in keys] for o in out])
    np.savez('/home/user/cheap/film4_feats.npz',F=F,keys=np.array(keys),pairs=pairs,rms=rms,Cw=Cw,imgs=imgs)
    print('done',round(time.time()-t),'placement rms median %.2f max %.2f'%(np.median(rms),rms.max()))
