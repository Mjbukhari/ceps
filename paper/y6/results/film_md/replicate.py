"""Build an OpenMM System of N copies of one molecule (from that molecule's System XML)."""
import openmm as mm, openmm.unit as u
def replicate(one_xml, nmol, box_nm, cutoff_nm=1.0, log=print):
    one = mm.XmlSerializer.deserialize(open(one_xml).read()) if isinstance(one_xml, str) else one_xml
    n = one.getNumParticles()
    s = mm.System()
    for k in range(nmol):
        for i in range(n): s.addParticle(one.getParticleMass(i))
    for c in range(one.getNumConstraints()):
        a, b, d = one.getConstraintParameters(c)
        for k in range(nmol): s.addConstraint(k*n+a, k*n+b, d)
    for f in one.getForces():
        if isinstance(f, mm.HarmonicBondForce):
            g = mm.HarmonicBondForce(); g.setUsesPeriodicBoundaryConditions(True)
            P = [f.getBondParameters(i) for i in range(f.getNumBonds())]
            for k in range(nmol):
                o = k*n
                for a, b, r, kk in P: g.addBond(o+a, o+b, r, kk)
            s.addForce(g)
        elif isinstance(f, mm.HarmonicAngleForce):
            g = mm.HarmonicAngleForce(); g.setUsesPeriodicBoundaryConditions(True)
            P = [f.getAngleParameters(i) for i in range(f.getNumAngles())]
            for k in range(nmol):
                o = k*n
                for a, b, c, t, kk in P: g.addAngle(o+a, o+b, o+c, t, kk)
            s.addForce(g)
        elif isinstance(f, mm.PeriodicTorsionForce):
            g = mm.PeriodicTorsionForce(); g.setUsesPeriodicBoundaryConditions(True)
            P = [f.getTorsionParameters(i) for i in range(f.getNumTorsions())]
            for k in range(nmol):
                o = k*n
                for a, b, c, d, per, ph, kk in P: g.addTorsion(o+a, o+b, o+c, o+d, per, ph, kk)
            s.addForce(g)
        elif isinstance(f, mm.NonbondedForce):
            g = mm.NonbondedForce(); g.setNonbondedMethod(mm.NonbondedForce.PME)
            g.setCutoffDistance(cutoff_nm*u.nanometer); g.setUseDispersionCorrection(True); g.setEwaldErrorTolerance(5e-4)
            g.setUseSwitchingFunction(f.getUseSwitchingFunction()); g.setSwitchingDistance(f.getSwitchingDistance())
            P = [f.getParticleParameters(i) for i in range(n)]
            E = [f.getExceptionParameters(i) for i in range(f.getNumExceptions())]
            for k in range(nmol):
                for q, sg, ep in P: g.addParticle(q, sg, ep)
            for k in range(nmol):
                o = k*n
                for a, b, q, sg, ep in E: g.addException(o+a, o+b, q, sg, ep)
            s.addForce(g)
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*v) for v in box_nm])
    log(f"system: {s.getNumParticles()} atoms, {s.getNumConstraints()} constraints")
    return s
