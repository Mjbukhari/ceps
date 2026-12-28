import numpy as np, pyvista as pv, sys
pv.OFF_SCREEN=True
Z=np.load('/mnt/project-files/y6-results/film_md_v2/film2_frame_0004ps.npz'); X=Z['X'].copy(); BOX=Z['box']
T=np.load('topo.npz'); Bh=T['Bh']; conj=T['conj']; el=np.load('elements.npy')
D=np.load('/mnt/project-files/y6-results/certificate/film4_feats.npz'); P=D['pairs']
C=X.mean(1); M0=3862; PART=[int(P[s,0]) for s in [13117,13126,13131,13165,13628,16076,16087,16093]]
inv=np.linalg.inv(BOX)
for m in PART:
    d=(C[m]-C[M0])@inv; sh=np.round(d)@BOX; X[m]-=sh
core=np.where(conj)[0]; c0=X[M0][core].mean(0)
U,S,Vt=np.linalg.svd(X[M0][core]-c0,full_matrices=False); R=Vt.copy()
if np.linalg.det(R)<0: R[2]*=-1
CPK={'N':'#3050F8','O':'#E8202A','S':'#E8C21F','F':'#3FBF4A'}
Bcore=[(i,j) for i,j in Bh if conj[i] and conj[j]]
el_rot=float(sys.argv[4]) if len(sys.argv)>4 else 0
p=pv.Plotter(off_screen=True,window_size=(int(sys.argv[1]),int(sys.argv[2])),lighting='light kit'); p.set_background('white')
for m in PART:
    Q=(X[m]-c0)@R.T
    pts=Q; cells=[q for i,j in Bcore for q in (2,i,j)]; pd=pv.PolyData(pts); pd.lines=np.array(cells)
    p.add_mesh(pd.tube(radius=0.16,n_sides=10),color='#1B8A8F',smooth_shading=True,ambient=0.3,opacity=1.0)
Q=(X[M0]-c0)@R.T
for i,j in Bcore: p.add_mesh(pv.Tube(Q[i],Q[j],radius=0.2,n_sides=12),color='#A4243B',smooth_shading=True,ambient=0.25)
for i in core:
    col=CPK.get(el[i],'#A4243B'); r=0.4 if el[i]=='C' else 0.48
    p.add_mesh(pv.Sphere(radius=r,center=Q[i],theta_resolution=20,phi_resolution=20),color=col,smooth_shading=True,specular=0.35,specular_power=25,ambient=0.22)
cam=np.array([0.0,-np.sin(np.radians(el_rot)),np.cos(np.radians(el_rot))])
p.camera.focal_point=(0,0,0); p.camera.position=tuple(cam*150); p.camera.up=(0,1,0) if el_rot<80 else (0,0,1); p.camera.view_angle=22
p.reset_camera(); p.camera.zoom(float(sys.argv[5]) if len(sys.argv)>5 else 1.2); p.enable_ssao(radius=1.5,bias=0.05,kernel_size=128); p.enable_anti_aliasing('ssaa')
p.screenshot(sys.argv[3]); print('ok')
