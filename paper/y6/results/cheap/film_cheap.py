import numpy as np, sys, itertools
sys.path.insert(0,'/home/user/cheap'); from mapping import map_to_ref, rmsd
H2MEV=27211.386; A2B=1/0.529177
ref=np.load('/home/user/cheap/ref_mol1.npz'); S0=list(ref['heavy_sym']); X0=ref['heavy_xyz']
st=np.load('/mnt/project-files/y6-kaggle/y6-film-md/film_start.npz'); core=st['core']; Z=st['Z']
d=np.load('/mnt/project-files/y6-results/film_md/film_frame_0025ps.npz'); X=d['X'].astype(float); B=d['box']
C=X[:,core]; r,p=map_to_ref(S0,X0,list(Z[core]),C[0]); print('film core -> ref mapping rmsd', round(r,3))
C=C[:,p]
com=C.mean(1); f=com@np.linalg.inv(B); shift=(np.floor(f)*-1)@B; Cw=C+shift[:,None,:]
imgs=np.array([np.array(t)@B for t in itertools.product([-1,0,1],repeat=3)])
pairs=np.load('/home/user/film/film25_pairs.npy'); print('pairs',len(pairs))
rms=np.array([rmsd(X0,C[i]) for i in range(len(C))]); print('core rmsd film vs crystal mol 1: median %.2f, 95%% %.2f, max %.2f A'%tuple(np.percentile(rms,[50,95,100])))
q1,q2,qh,ql=ref['q1'],ref['q2'],ref['qh'],ref['ql']
out=np.zeros((len(pairs),8))
for n,(i,j,im,dmin,dc) in enumerate(pairs):
    i,j,im=int(i),int(j),int(im); XA=Cw[i]; XB=Cw[j]+imgs[im]
    Di=1/(np.linalg.norm(XA[:,None]-XB[None],axis=2)*A2B)
    out[n]=[q1@Di@q1, q1@Di@q2, q2@Di@q1, q2@Di@q2, -(qh@Di@ql), -(ql@Di@qh), dmin, np.linalg.norm(XA.mean(0)-XB.mean(0))]
out[:,:6]*=H2MEV
np.save('/home/user/cheap/film_cheap.npy',out); np.save('/home/user/cheap/film_core_rmsd.npy',rms)
J=np.abs(out[:,0]); eh=np.minimum(out[:,4],out[:,5])
print('|J11| meV: median %.1f, 90%% %.1f, 99%% %.1f, max %.1f'%tuple(np.percentile(J,[50,90,99,100])))
print('pairs with |J11|>20 meV:',(J>20).sum(),' >50 meV:',(J>50).sum())
print('e-h Coulomb (lower CT) meV: median %.0f, 1%% %.0f, min %.0f'%(np.median(eh),np.percentile(eh,1),eh.min()))
