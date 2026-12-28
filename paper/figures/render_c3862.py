import numpy as np, pyvista as pv, sys
pv.OFF_SCREEN=True
Z=np.load('/mnt/project-files/y6-results/film_md_v2/film2_frame_0004ps.npz'); X=Z['X'].copy(); BOX=Z['box']
T=np.load('topo.npz'); Bc=T['Bc']; Bh=T['Bh']; conj=T['conj']
D=np.load('/mnt/project-files/y6-results/certificate/film4_feats.npz'); P=D['pairs']
N=len(X); C=X.mean(1); cen=C.mean(0)
M0=3862; PART=[int(P[s,0]) for s in [13117,13126,13131,13165,13628,16076,16087,16093]]
inv=np.linalg.inv(BOX)
for m in PART:  # nearest image to 3862
    d=(C[m]-C[M0])@inv; sh=np.round(d)@BOX; X[m]-=sh; C[m]-=sh
Bch=np.array([b for b in Bh if not (conj[b[0]] and conj[b[1]])])
v=np.array([0.55,1.0,0.45]); v/=np.linalg.norm(v)
cl=C[[M0]+PART].mean(0)
# drill: remove molecules between cluster and camera within radius R
rel=C-cl; along=rel@v; perp=np.linalg.norm(rel-np.outer(along,v),axis=1)
drill=(along>4)&(perp<26)
keep=[m for m in range(N) if not drill[m] and m!=M0 and m not in PART]
def mesh(mols,Bset,r,ns=8):
    pts=[];cells=[];o=0
    for m in mols:
        pts.append(X[m]-cen); cells+=[q for i,j in Bset for q in (2,o+i,o+j)]; o+=187
    Pp=np.vstack(pts); pd=pv.PolyData(Pp); pd.lines=np.array(cells); pd['depth']=Pp@v; return pd.tube(radius=r,n_sides=ns,capping=False)
W,H=int(sys.argv[1]),int(sys.argv[2])
p=pv.Plotter(off_screen=True,window_size=(W,H),lighting='light kit'); p.set_background('white')
from matplotlib.colors import LinearSegmentedColormap as LS
cm1=LS.from_list('c',['#d9dee2','#f0f2f4']); cm2=LS.from_list('k',['#8794a2','#cfd5db'])
p.add_mesh(mesh(keep,Bch,0.30,5),scalars='depth',cmap=cm1,clim=(-200,200),show_scalar_bar=False,smooth_shading=True,ambient=0.25,diffuse=0.75)
p.add_mesh(mesh(keep,Bc,0.55,7),scalars='depth',cmap=cm2,clim=(-200,200),show_scalar_bar=False,smooth_shading=True,ambient=0.2,diffuse=0.8,specular=0.15)
p.add_mesh(mesh(PART,Bh,0.85,10),color='#1B8A8F',smooth_shading=True,ambient=0.25,specular=0.3,specular_power=20)
p.add_mesh(mesh([M0],Bh,1.15,12),color='#A4243B',smooth_shading=True,ambient=0.25,specular=0.4,specular_power=20)
import itertools
fr=(C[keep]-cen)@inv; f0=fr.min(0)-0.02; f1=fr.max(0)+0.02
corn={k:np.array([(f0,f1)[k[i]][i] for i in range(3)])@BOX for k in itertools.product((0,1),repeat=3)}
for k,P0 in corn.items():
    for e in range(3):
        if k[e]==0:
            k2=list(k); k2[e]=1; p.add_mesh(pv.Line(P0,corn[tuple(k2)]),color='#3a3a3a',line_width=2.2)
p.camera.focal_point=(0,0,0); p.camera.position=tuple(v*900); p.camera.up=(0,0,1); p.camera.view_angle=24
p.reset_camera(); p.camera.zoom(1.12)
p.enable_ssao(radius=5,bias=0.3,kernel_size=128,blur=True); p.enable_anti_aliasing('ssaa')
p.screenshot(sys.argv[3]); print('ok', drill.sum())
