import numpy as np, sys
from scipy.spatial import cKDTree
d=np.load(sys.argv[1]); X=d['X'].astype(float); B=d['box']; nm,n=X.shape[:2]
st=np.load('/mnt/project-files/y6-kaggle/y6-film-md/film_start.npz'); core=st['core']; X0=st['X'].astype(float)
C=X[:,core]; com=C.mean(1)
# make molecules whole is assumed (positions not wrapped); wrap COMs into box for neighbour search
Bi=np.linalg.inv(B); f=com@Bi; fw=f-np.floor(f); comw=fw@B; shift=(fw-f)@B
Cw=C+shift[:,None,:]
# neighbour candidates via COM distance < 30 A with PBC (search with images)
import itertools
imgs=np.array([np.array(t)@B for t in itertools.product([-1,0,1],repeat=3)])
allc=np.vstack([comw+t for t in imgs]); idx=np.tile(np.arange(nm),27); img=np.repeat(np.arange(27),nm)
T=cKDTree(allc)
pairs={}
for i in range(nm):
    for k in T.query_ball_point(comw[i],30.0):
        j=idx[k]
        if j==i and img[k]==13: continue
        key=(min(i,j),max(i,j),img[k] if i<j else 26-img[k])
        if key in pairs: continue
        dmin=cKDTree(Cw[j]+imgs[img[k]]).query(Cw[i])[0].min()
        if dmin<5.0: pairs[key]=(dmin, np.linalg.norm(comw[i]-comw[j]-imgs[img[k]]))
ds=np.array([v[0] for v in pairs.values()])
print('film', sys.argv[1].split('/')[-1], 'molecules', nm, 'contact pairs (<5 A)', len(pairs), 'per molecule', round(2*len(pairs)/nm,2))
print(' close pi contacts (<3.6 A) per molecule', round(2*(ds<3.6).sum()/nm,2), ' min-distance quartiles', np.percentile(ds,[5,25,50,75]).round(2))
# decorrelation of the 250 tiles: spread of the same molecule across tiles (relative to its tile centre)
t=X0.reshape(250,16,n,3); x=X.reshape(250,16,n,3)
r0=(x[:,:,core]-x[:,:,core].mean(2,keepdims=True))  # internal geometry of each core
spread=np.sqrt(((r0-r0.mean(0))**2).sum(-1).mean())
print(' rms difference of core shapes between the 250 copies (A):', round(float(spread),3))
np.save('/home/user/film/film25_pairs.npy', np.array([[k[0],k[1],k[2],v[0],v[1]] for k,v in pairs.items()]))
