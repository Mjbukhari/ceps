import numpy as np, sys, time
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.optimize import minimize
import openmm as mm, openmm.unit as u
from openff.toolkit import Molecule, ForceField
from tblite.interface import Calculator
sys.path.insert(0,'/home/user/cheap')

from torsion_helpers import dihedral, dih_grad
HA2KCAL=627.5095; A2B=1/0.529177
smi='O=C1/C(=C\\c2cccs2)C(=C(C#N)C#N)c2cc(F)c(F)cc21'
rm=Chem.AddHs(Chem.MolFromSmiles(smi)); AllChem.EmbedMolecule(rm,randomSeed=7); AllChem.MMFFOptimizeMolecule(rm)
# dihedral S - C(thio) - CH = C(end)
patt=Chem.MolFromSmarts('[s]~[c]-[CH1]=[C]'); q=rm.GetSubstructMatch(patt); print('dihedral atoms',q)
X0=rm.GetConformer().GetPositions()
# Sage 2.2.1 with MMFF94 charges, as in the film
props=AllChem.MMFFGetMoleculeProperties(rm); ch=np.array([props.GetMMFFPartialCharge(i) for i in range(rm.GetNumAtoms())])
off=Molecule.from_rdkit(rm,allow_undefined_stereo=True); off.partial_charges=ch*u.elementary_charge if False else None
from openff.units import unit as ou
off.partial_charges=ch*ou.elementary_charge
ff=ForceField('openff_unconstrained-2.2.1.offxml')
inter=ff.create_interchange(off.to_topology(),charge_from_molecules=[off])
sysx=inter.to_openmm(combine_nonbonded_forces=True)
for f in sysx.getForces():
    if isinstance(f,mm.NonbondedForce): f.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
ctx=mm.Context(sysx,mm.VerletIntegrator(1e-3),mm.Platform.getPlatformByName('CPU'))
# which Sage torsion applies to the central bond
lab=ff.label_molecules(off.to_topology())[0]['ProperTorsions']
for k,v in lab.items():
    if set(k[1:3])=={q[1],q[2]}: print('Sage torsion on the link',k,v.id,v.smirks,[ (p, kk) for p,kk in zip(v.periodicity,v.k)])
def e_sage(X):
    ctx.setPositions(X*0.1); s=ctx.getState(getEnergy=True,getForces=True)
    return s.getPotentialEnergy().value_in_unit(u.kilocalorie_per_mole), -s.getForces(asNumpy=True).value_in_unit(u.kilocalorie_per_mole/u.angstrom)
nums=np.array([a.GetAtomicNum() for a in rm.GetAtoms()])
def e_gfn2(X):
    c=Calculator('GFN2-xTB',nums,X*A2B); c.set('verbosity',0); r=c.singlepoint()
    return r.get('energy')*HA2KCAL, r.get('gradient')*HA2KCAL*A2B
def relax(X,efun,target,k=2.0,steps=500):
    sh=X.shape
    def f(x):
        Y=x.reshape(sh); E,gr=efun(Y); d=(dihedral(Y,q)-target+180)%360-180
        gr=gr.copy(); dg=dih_grad(Y,q)
        for n,a in enumerate(q): gr[a]+=2*k*d*dg[n]
        return E+k*d*d, gr.ravel()
    r=minimize(f,X.ravel(),jac=True,method='L-BFGS-B',options={'maxiter':steps,'gtol':1e-3})
    Y=r.x.reshape(sh); return efun(Y)[0],Y,dihedral(Y,q)
targets=np.arange(0,360,15)-180
res={}
for name,ef in (('sage',e_sage),('gfn2',e_gfn2)):
    t0=time.time(); X=X0.copy(); E=[]
    e,X,ph=relax(X,ef,targets[0],steps=2000)
    for tg in targets:
        e,X,ph=relax(X,ef,tg); E.append((tg,ph,e))
    E=np.array(E); E[:,2]-=E[:,2].min(); res[name]=E; print(name,'done %.0fs'%(time.time()-t0))
print('\n dihedral  Sage   GFN2  (kcal/mol, relaxed)')
for a,b in zip(res['sage'],res['gfn2']): print(f'{a[0]:6.0f}  {a[2]:6.2f} {b[2]:6.2f}   (got {a[1]:6.1f}/{b[1]:6.1f})')
# Boltzmann spread at 300 K around each method's minimum
kT=0.5962
for n,E in res.items():
    w=np.exp(-E[:,2]/kT); ph=E[:,1]; imin=np.argmin(E[:,2])
    dev=np.abs((ph-ph[imin]+180)%360-180); print(n,'minimum at %.0f deg; 300 K weight beyond 30 deg from it: %.0f%%'%(ph[imin],100*w[dev>30].sum()/w.sum()))
np.save('/home/user/cheap/frag_scan.npy',np.array([res['sage'],res['gfn2']]))
