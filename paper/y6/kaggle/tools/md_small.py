import sys, numpy as np, time, pickle
import openmm as mm, openmm.app as app, openmm.unit as u
from openff.toolkit import ForceField, Molecule, Topology
from openff.units import unit as ou
inp, outp, nsteps_npt = sys.argv[1], sys.argv[2], int(sys.argv[3])
d=np.load(inp); X=d['X']; box=d['box']; core=d['core']; nmol=len(X)
mol=Molecule.from_file('/home/user/film/y6_full_conf.sdf')
mol.partial_charges=pickle.load(open('/home/user/film/y6_charges.pkl','rb'))*ou.elementary_charge
top=Topology.from_molecules([mol]*nmol)
top.box_vectors=box*ou.angstrom
ff=ForceField('openff-2.2.1.offxml')
t=time.time(); inter=ff.create_interchange(top, charge_from_molecules=[mol]); print('interchange',time.time()-t,flush=True)
inter.positions=X.reshape(-1,3)*ou.angstrom
system=inter.to_openmm_system(); omm_top=inter.to_openmm_topology()
for f in system.getForces():
    if isinstance(f, mm.NonbondedForce):
        f.setNonbondedMethod(mm.NonbondedForce.PME); f.setCutoffDistance(1.0*u.nanometer); f.setUseDispersionCorrection(True)
# restraints on core heavy atoms
rest=mm.CustomExternalForce('0.5*k*periodicdistance(x,y,z,x0,y0,z0)^2'); rest.addGlobalParameter('k',2000.0)
for p in ('x0','y0','z0'): rest.addPerParticleParameter(p)
pos=X.reshape(-1,3)/10.0; n=X.shape[1]
for m in range(nmol):
    for i in core: rest.addParticle(m*n+int(i), list(pos[m*n+int(i)]))
system.addForce(rest)
system.addForce(mm.MonteCarloFlexibleBarostat(1.0*u.bar, 300*u.kelvin, 25, True))
integ=mm.LangevinMiddleIntegrator(300*u.kelvin, 1/u.picosecond, float(sys.argv[4])*u.picoseconds); print("constraints", system.getNumConstraints(), flush=True)
for f in system.getForces():
    pass
# constraints on H bonds: interchange gives none; add HBonds constraints manually
plat=mm.Platform.getPlatformByName('CPU')
bv=box/10.0
sim=app.Simulation(omm_top, system, integ, plat)
sim.context.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in bv])
sim.context.setPositions(pos)
print('E0', sim.context.getState(getEnergy=True).getPotentialEnergy(), flush=True)
# stage 0: soft-sphere repulsion only (no LJ/Coulomb) to pull apart overlapping side chains
import copy
soft=mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
nbi=[i for i,f in enumerate(soft.getForces()) if isinstance(f, mm.NonbondedForce)][0]
nb=soft.getForce(nbi)
cs=mm.CustomNonbondedForce('500*step(0.3-r)*(1-r/0.3)^2')
cs.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic); cs.setCutoffDistance(0.3*u.nanometer)
for i in range(soft.getNumParticles()): cs.addParticle([])
for i in range(nb.getNumExceptions()):
    a,b,q,sg,ep=nb.getExceptionParameters(i); cs.addExclusion(a,b)
for i in [i for i,f in enumerate(soft.getForces()) if isinstance(f,(mm.NonbondedForce, mm.MonteCarloFlexibleBarostat))][::-1]:
    soft.removeForce(i)
soft.addForce(cs)
def constraints_to_bonds(sysx):
    hb=mm.HarmonicBondForce(); hb.setUsesPeriodicBoundaryConditions(True)
    while sysx.getNumConstraints():
        a,b,l=sysx.getConstraintParameters(0); hb.addBond(a,b,l,300000.0); sysx.removeConstraint(0)
    sysx.addForce(hb)
constraints_to_bonds(soft)
i0=mm.LangevinMiddleIntegrator(300*u.kelvin, 5/u.picosecond, 0.0005*u.picoseconds)
s0=app.Simulation(omm_top, soft, i0, plat); s0.context.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in bv]); s0.context.setPositions(pos)
print('soft E0', s0.context.getState(getEnergy=True).getPotentialEnergy(), flush=True)
s0.minimizeEnergy(maxIterations=3000); s0.context.setVelocitiesToTemperature(300*u.kelvin); s0.step(4000); s0.minimizeEnergy(maxIterations=3000)
print('soft E1', s0.context.getState(getEnergy=True).getPotentialEnergy(), flush=True)
from rdkit import Chem
_rm=Chem.MolFromMolFile('/home/user/film/y6_full_conf.sdf',removeHs=False)
import networkx as nx
_G=nx.Graph([(b.GetBeginAtomIdx(),b.GetEndAtomIdx()) for b in _rm.GetBonds()])
_order=list(nx.bfs_edges(_G,0))
def make_whole(P, B):
    # P (N,3) nm, B rows = box vectors (nm); move every atom to the image nearest its BFS parent
    P=P.copy(); Bi=np.linalg.inv(B)
    for m in range(nmol):
        o=m*n
        for a,b in _order:
            d=P[o+b]-P[o+a]; f=d@Bi; d=d-np.round(f)@B; P[o+b]=P[o+a]+d
    return P
_B=np.array(s0.context.getState().getPeriodicBoxVectors().value_in_unit(u.nanometer))
_P=make_whole(np.array(s0.context.getState(getPositions=True).getPositions().value_in_unit(u.nanometer)), _B)
_P0=np.array(s0.context.getState(getPositions=True).getPositions().value_in_unit(u.nanometer))
bl0=max(np.linalg.norm(_P0[m*n+a]-_P0[m*n+b]) for m in range(nmol) for a,b in _G.edges())
bl1=max(np.linalg.norm(_P[m*n+a]-_P[m*n+b]) for m in range(nmol) for a,b in _G.edges())
print('max bond before/after whole (nm)', bl0, bl1, 'box', _B.round(3).tolist(), flush=True)
s0.context.setPositions(_P)
# stage 1: full force field without constraints, minimize
full_nc=mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
constraints_to_bonds(full_nc)
for i in [i for i,f in enumerate(full_nc.getForces()) if isinstance(f, mm.MonteCarloFlexibleBarostat)][::-1]: full_nc.removeForce(i)
s1=app.Simulation(omm_top, full_nc, mm.VerletIntegrator(0.0005*u.picoseconds), plat)
s1.context.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in bv]); s1.context.setPositions(s0.context.getState(getPositions=True).getPositions())
print('full (no constraints) E', s1.context.getState(getEnergy=True).getPotentialEnergy(), flush=True)
s1.minimizeEnergy(maxIterations=5000)
P1=np.array(s1.context.getState(getPositions=True).getPositions().value_in_unit(u.nanometer))
dev=[]
for ci in range(system.getNumConstraints()):
    a,b,l=system.getConstraintParameters(ci); dev.append(abs(np.linalg.norm(P1[a]-P1[b])-l.value_in_unit(u.nanometer)))
dev=np.array(dev); print('constraint dev max (nm)', dev.max(), 'n>0.02', (dev>0.02).sum(), 'nan pos', np.isnan(P1).sum(), flush=True)
print('full (no constraints) Emin', s1.context.getState(getEnergy=True).getPotentialEnergy(), flush=True)
sim.context.setPositions(s1.context.getState(getPositions=True).getPositions())
sim.context.applyConstraints(1e-6)
print('E after soft', sim.context.getState(getEnergy=True).getPotentialEnergy(), flush=True)
sim.minimizeEnergy(maxIterations=5000)
print('Emin', sim.context.getState(getEnergy=True).getPotentialEnergy(), flush=True)
def dens():
    st=sim.context.getState(); b=np.array(st.getPeriodicBoxVectors().value_in_unit(u.nanometer)); V=abs(np.linalg.det(b))
    M=sum(system.getParticleMass(i).value_in_unit(u.dalton) for i in range(system.getNumParticles()))
    return M*1.66054/V/1000
sim.context.setVelocitiesToTemperature(300*u.kelvin)
# barostat off during restrained heating: set pressure huge period by default frequency 25; keep
t=time.time()
for k in [2000.0, 500.0, 100.0, 0.0]:
    sim.context.setParameter('k',k); sim.step(5000 if k>0 else nsteps_npt)
    st=sim.context.getState(getEnergy=True)
    print(f'k={k} steps done, E={st.getPotentialEnergy()}, density {dens():.3f} g/cm3, {time.time()-t:.0f} s', flush=True)
st=sim.context.getState(getPositions=True, enforcePeriodicBox=False)
P=np.array(st.getPositions().value_in_unit(u.angstrom)).reshape(nmol,n,3)
B=np.array(st.getPeriodicBoxVectors().value_in_unit(u.angstrom))
np.savez(outp, X=P, box=B, core=core, Z=d['Z'])
with open(outp.replace('.npz','.xml'),'w') as fh: fh.write(mm.XmlSerializer.serialize(system))
print('saved', outp)
