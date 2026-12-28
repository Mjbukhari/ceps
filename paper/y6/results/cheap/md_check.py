import sys, numpy as np, time
import openmm as mm, openmm.unit as u
sys.path.insert(0,'/mnt/project-files/y6-kaggle/tools'); from replicate import replicate
sys.path.insert(0,'/home/user/cheap'); from torsion_helpers import dihedral
xml=sys.argv[1]; PS=float(sys.argv[2])
d=np.load('/home/user/film/cell221_md2.npz'); X=d['X'].astype(float); box=d['box']; nmol,n=X.shape[:2]
s=replicate(xml,nmol,box/10.0,log=lambda *a:None); s.addForce(mm.MonteCarloFlexibleBarostat(1*u.bar,300*u.kelvin,25,True))
integ=mm.LangevinMiddleIntegrator(300*u.kelvin,1/u.picosecond,0.002*u.picoseconds)
ctx=mm.Context(s,integ,mm.Platform.getPlatformByName('CPU'),{'Threads':'2'})
ctx.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in box/10.0]); ctx.setPositions(X.reshape(-1,3)/10.0)
mm.LocalEnergyMinimizer.minimize(ctx,10.0,500); ctx.setVelocitiesToTemperature(300*u.kelvin,1)
links=[(17,16,15,14),(32,33,46,47)]
def twist():
    P=ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.angstrom).reshape(nmol,n,3)
    a=np.array([[dihedral(x,l) for l in links] for x in P]).ravel(); return np.minimum(np.abs(a),180-np.abs(a))
print('start: median twist %.0f deg'%np.median(twist()),flush=True)
t0=time.time(); A=[]
for k in range(int(PS)):
    integ.step(500)
    if k>=PS/2: A.append(twist())
    print(f'{k+1} ps  median twist {np.median(twist()):.0f}  ({time.time()-t0:.0f}s)',flush=True)
A=np.concatenate(A); print('second half: median %.0f deg, 90%% %.0f, >30 deg %.0f%%'%(np.median(A),np.percentile(A,90),100*(A>30).mean()))
