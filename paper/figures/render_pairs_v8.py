import numpy as np, pyvista as pv, itertools
pv.OFF_SCREEN=True
Z=np.load('/mnt/project-files/y6-results/film_md_v2/film2_frame_0004ps.npz'); X=Z['X']; box=Z['box']
T=np.load('topo.npz'); Bh=T['Bh']; conj=T['conj']; el=np.load('elements.npy')
D=np.load('/mnt/project-files/y6-results/certificate/film4_feats.npz'); P=D['pairs']
heavy=np.array([e!='H' for e in el])
CPK={'N':'#3050F8','O':'#E8202A','S':'#E8C21F','F':'#3FBF4A'}
CA,CB='#A4243B','#1B8A8F'
import sys
for k,s in enumerate([int(a) for a in sys.argv[1:]]):
    a,b=int(P[s,0]),int(P[s,1]); best=None
    for n in itertools.product([-1,0,1],repeat=3):
        Yb=X[b]+np.array(n)@box
        d=np.min(np.linalg.norm(X[a][conj][:,None]-Yb[conj][None],axis=2))
        if best is None or d<best[0]: best=(d,Yb)
    print(s,a,b,'dmin core',round(best[0],2),'file dmin',round(P[s,3],2))
    Y=np.vstack([X[a],best[1]]); core=np.r_[np.where(conj)[0],187+np.where(conj)[0]]
    c0=Y[core].mean(0); U,S,Vt=np.linalg.svd(Y[core]-c0,full_matrices=False); R=Vt.copy()
    if np.linalg.det(R)<0: R[2]*=-1
    p=pv.Plotter(off_screen=True,window_size=(1500,1000),lighting='light kit'); p.set_background('white')
    for M,cc in ((X[a],CA),(best[1],CB)):
        Q=(M-c0)@R.T
        for i,j in Bh:
            ch=not(conj[i] and conj[j])
            p.add_mesh(pv.Tube(Q[i],Q[j],radius=0.12 if ch else 0.2,n_sides=12),color='#b9bfc5' if ch else cc,smooth_shading=True,ambient=0.25)
        for i in np.where(conj)[0]:
            col=CPK.get(el[i],cc); r=0.42 if el[i]=='C' else 0.5
            p.add_mesh(pv.Sphere(radius=r,center=Q[i],theta_resolution=24,phi_resolution=24),color=col,smooth_shading=True,specular=0.35,specular_power=25,ambient=0.22)
    p.camera.focal_point=(0,0,0); p.camera.position=(0,-25,120); p.camera.up=(0,1,0); p.camera.view_angle=20
    p.reset_camera(); p.camera.zoom(1.35); p.enable_ssao(radius=1.5,bias=0.05,kernel_size=128); p.enable_anti_aliasing('ssaa')
    p.screenshot(f'v8_pair_{s}.png')
