import numpy as np, sys, json
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.optimize import minimize
import openmm as mm, openmm.unit as u
from openff.toolkit import Molecule, ForceField
from openff.units import unit as ou
sys.path.insert(0,'/home/user/cheap'); from torsion_helpers import dihedral, dih_grad
src=sys.argv[1] if len(sys.argv)>1 else 'gfn2'
G=np.load('/home/user/cheap/gfn2_geoms.npz'); XQ=G['X']; q=tuple(int(a) for a in G['q']); phis=G['E'][:,1]
if src=='gfn2': EQ=G['E'][:,2]
else:
    E={}
    for l in open('/home/user/cheap/dft_sp.log'):
        if 'B3LYP' in l: E[round(float(l.split()[0]))]=float(l.split()[3])
    E[0]=-1433.90972184; E[90]=-1433.89245641
    sel=[k for k,p in enumerate(G['E'][:,0]) if round(p) in E]; XQ=XQ[sel]; phis=phis[sel]
    EQ=np.array([E[round(G['E'][k,0])] for k in sel])*627.5095; EQ-=EQ.min()
rm=Chem.MolFromMolFile('/home/user/cheap/frag.mol',removeHs=False)
props=AllChem.MMFFGetMoleculeProperties(rm); ch=np.array([props.GetMMFFPartialCharge(i) for i in range(rm.GetNumAtoms())])
off=Molecule.from_rdkit(rm,allow_undefined_stereo=True); off.partial_charges=ch*ou.elementary_charge
ff=ForceField('openff_unconstrained-2.2.1.offxml')
sysx=ff.create_interchange(off.to_topology(),charge_from_molecules=[off]).to_openmm(combine_nonbonded_forces=True)
for f in sysx.getForces():
    if isinstance(f,mm.NonbondedForce): f.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    if isinstance(f,mm.PeriodicTorsionForce): tf=f
link={q[1],q[2]}; zeroed=[]
for i in range(tf.getNumTorsions()):
    a,b,c,d,n,ph,k=tf.getTorsionParameters(i)
    if {b,c}==link: tf.setTorsionParameters(i,a,b,c,d,n,ph,0); zeroed.append((a,b,c,d,n,ph.value_in_unit(u.degree),k.value_in_unit(u.kilocalorie_per_mole)))
print('zeroed Sage terms on the link:',zeroed)
new=[tf.addTorsion(*q,n,0,0) for n in (1,2,3,4)]
ctx=mm.Context(sysx,mm.VerletIntegrator(1e-3),mm.Platform.getPlatformByName('CPU'))
def setk(K):
    for i,n,k in zip(new,(1,2,3,4),K): tf.setTorsionParameters(i,*q,n,0,k*4.184)
    tf.updateParametersInContext(ctx)
def emm(X):
    ctx.setPositions(X*0.1); s=ctx.getState(getEnergy=True,getForces=True)
    return s.getPotentialEnergy().value_in_unit(u.kilocalorie_per_mole), -s.getForces(asNumpy=True).value_in_unit(u.kilocalorie_per_mole/u.angstrom)
def relax(X,target,k=5.0):
    sh=X.shape
    def f(x):
        Y=x.reshape(sh); E,gr=emm(Y); d=(dihedral(Y,q)-target+180)%360-180
        gr=gr.copy(); dg=dih_grad(Y,q)
        for n,a in enumerate(q): gr[a]+=2*k*d*dg[n]
        return E+k*d*d, gr.ravel()
    r=minimize(f,X.ravel(),jac=True,method='L-BFGS-B',options={'maxiter':3000,'gtol':1e-3}); Y=r.x.reshape(sh)
    return emm(Y)[0],Y
def profile(K):
    setk(K); return np.array([relax(XQ[j],phis[j])[0] for j in range(len(XQ))])
K=np.zeros(4)
for it in range(4):   # refit with relaxed MM geometries until stable
    E0=profile(np.zeros(4)) if it==0 else None
    # residual on MM geometries relaxed with the current K (remove current torsion energy)
    setk(K); EM=[];TOR=[]
    for j in range(len(XQ)):
        e,Y=relax(XQ[j],phis[j]); ph=np.radians(dihedral(Y,q)); EM.append(e); TOR.append(sum(K[n-1]*(1+np.cos(n*ph)) for n in (1,2,3,4)))
    base=np.array(EM)-np.array(TOR); R=EQ-base
    A=np.c_[[[1+np.cos(n*np.radians(p)) for n in (1,2,3,4)] for p in phis],np.ones(len(phis))]
    sol=np.linalg.lstsq(A,R,rcond=None)[0]; Knew=sol[:4]
    print(f'iter {it}: k1..k4 = {np.round(Knew,3)} kcal/mol')
    if np.abs(Knew-K).max()<0.02: K=Knew; break
    K=Knew
P=profile(K); P-=P.min()
print('\n angle   target  Sage-orig*  Sage-fitted   (*orig = link torsion zeroed? no: see below)')
setk(np.zeros(4))
for i,(a,b,c,d,n,ph,k) in enumerate(zeroed): pass
# original Sage profile from the earlier scan for reference
orig=np.load('/home/user/cheap/frag_scan.npy')[0]
for j,p in enumerate(phis):
    o=orig[np.argmin(np.abs(((orig[:,0]-p)+180)%360-180)),2]
    print(f'{p:6.0f}  {EQ[j]:7.2f}  {o:7.2f}  {P[j]:7.2f}')
print('rms fitted vs target %.2f kcal/mol'%np.sqrt(np.mean((P-EQ)**2)))
kT=0.5962; w=np.exp(-P/kT); print('300 K weight beyond 30 deg (fitted, 0-180 grid): %.0f%%'%(100*w[np.abs(phis)>30].sum()/w.sum()))
json.dump({'src':src,'k_kcal':K.tolist(),'periodicities':[1,2,3,4],'phase_deg':0,'zeroed_sage':[z[:4] for z in zeroed]},open(f'/home/user/cheap/torsion_fit_{src}.json','w'))
