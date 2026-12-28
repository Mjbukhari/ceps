import numpy as np, pyvista as pv, json, sys
pv.OFF_SCREEN=True
P=json.load(open('/mnt/project-files/y6-kaggle/y6-ceps-pairs-v2/pairs.json'))
CPK={'N':'#3050F8','O':'#E8202A','S':'#E8C21F','F':'#3FBF4A','H':'#E8E8E8'}
def mol(m):
    a=P['molecules'][str(m)]; return [s for s,_ in a],np.array([x for _,x in a])
def draw(mols,cols,fn,ws=(1500,1000),hide_H=True,view=None):
    allx=np.vstack([mol(m)[1] for m in mols]); c0=allx.mean(0); U,S,Vt=np.linalg.svd(allx-c0); R=Vt
    if np.linalg.det(R)<0: R[2]*=-1
    p=pv.Plotter(off_screen=True,window_size=ws,lighting='light kit'); p.set_background('white')
    for m,cc in zip(mols,cols):
        s,x=mol(m); X=(x-c0)@R.T
        d=np.linalg.norm(X[:,None]-X[None],axis=-1)
        cut=np.where((np.array(s)[:,None]=='S')|(np.array(s)[None,:]=='S'),1.95,1.70)
        for i in range(len(s)):
            for j in range(i+1,len(s)):
                if d[i,j]<cut[i,j] and not(hide_H and ('H' in (s[i],s[j]))):
                    p.add_mesh(pv.Tube(X[i],X[j],radius=0.2,n_sides=12),color=cc,smooth_shading=True,ambient=0.25)
        for i in range(len(s)):
            if hide_H and s[i]=='H': continue
            p.add_mesh(pv.Sphere(radius=0.42 if s[i]=='C' else 0.5,center=X[i],theta_resolution=24,phi_resolution=24),color=CPK.get(s[i],cc),smooth_shading=True,specular=0.35,specular_power=25,ambient=0.22)
    p.camera.focal_point=(0,0,0); p.camera.position=view or (0,-25,120); p.camera.up=(0,1,0); p.camera.view_angle=20
    p.reset_camera(); p.camera.zoom(1.3); p.enable_ssao(radius=1.5,bias=0.05,kernel_size=128); p.enable_anti_aliasing('ssaa'); p.screenshot(fn)
draw([1,17],['#A4243B','#1B8A8F'],'crys_c07.png',view=(0,-120,40))
draw([1],['#5d6b78'],'mono.png',ws=(1400,800))
print('ok')
