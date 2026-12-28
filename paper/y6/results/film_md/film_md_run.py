"""Film MD on Kaggle GPU: N copies of Y6 (OpenFF Sage 2.2.1, MMFF94 charges), PME, 300 K, 1 bar.
Resumable: finished segments are read back from earlier outputs attached as inputs."""
import sys, os, glob, time, json, numpy as np
import openmm as mm, openmm.unit as u
sys.path.insert(0, "/kaggle/working")
from replicate import replicate
OUT = "/kaggle/working"; BUDGET_H = float(sys.argv[1]); TOTAL_PS = float(sys.argv[2])
PLATFORM = sys.argv[3] if len(sys.argv) > 3 else "GPU"; SEG_PS = float(sys.argv[4]) if len(sys.argv) > 4 else 10.0; MIN_ITERS = int(sys.argv[5]) if len(sys.argv) > 5 else 2000
logf = open(f"{OUT}/log_film_md.txt", "a")
def log(s): print(s, flush=True); logf.write(s + "\n"); logf.flush()
start = time.time()
inp = sorted(glob.glob("/kaggle/input/**/film_start.*", recursive=True))[-1]
d = np.load(inp); X = d["X"].astype(float); box = d["box"]; nmol, n = X.shape[:2]
log(f"film: {nmol} molecules x {n} atoms, box (A) {np.round(box,1).tolist()}")
one = sorted(glob.glob("/kaggle/input/**/y6_one.*", recursive=True))[-1]
system = replicate(one, nmol, box / 10.0, log=log)
system.addForce(mm.MonteCarloFlexibleBarostat(1.0 * u.bar, 300 * u.kelvin, 25, True))
integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
plat = None
cands = (("CPU", {"Threads": str(os.cpu_count())}),) if PLATFORM == "CPU" else (("CUDA", {"Precision": "mixed"}), ("OpenCL", {"Precision": "mixed"})) + ((("CPU", {}),) if nmol <= 64 else ())
for name, props in cands:
    try:
        plat = mm.Platform.getPlatformByName(name)
        ctx = mm.Context(system, integ, plat, props); log(f"platform {name}"); break
    except Exception as e:
        log(f"platform {name} not usable: {e}"); integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
if plat is None or 'ctx' not in dir():
    raise SystemExit('no GPU platform for OpenMM: send this log')
# resume from the newest checkpoint of an earlier run, if attached
done_ps = 0.0
cks = sorted(glob.glob("/kaggle/input/**/film_checkpoint.json", recursive=True) + glob.glob(f"{OUT}/film_checkpoint.json"))
best = None
for c in cks:
    j = json.load(open(c))
    if best is None or j["ps"] > best[1]["ps"]: best = (c, j)
if best:
    st = os.path.join(os.path.dirname(best[0]), "film_state.xml")
    ctx.setState(mm.XmlSerializer.deserialize(open(st).read())); done_ps = best[1]["ps"]
    log(f"resumed at {done_ps} ps from {best[0]}")
else:
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in box / 10.0]); ctx.setPositions(X.reshape(-1, 3) / 10.0)
    log(f"E start {ctx.getState(getEnergy=True).getPotentialEnergy()}")
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, MIN_ITERS)
    log(f"E min {ctx.getState(getEnergy=True).getPotentialEnergy()}")
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 1)
mass = sum(system.getParticleMass(i).value_in_unit(u.dalton) for i in range(n)) * nmol
while done_ps < TOTAL_PS - 1e-6:
    t0 = time.time()
    integ.step(int(SEG_PS / 0.002))
    done_ps += SEG_PS
    st = ctx.getState(getPositions=True, getEnergy=True, enforcePeriodicBox=False)
    B = np.array(st.getPeriodicBoxVectors().value_in_unit(u.angstrom)); V = abs(np.linalg.det(B))
    P = np.array(st.getPositions().value_in_unit(u.angstrom), dtype=np.float32).reshape(nmol, n, 3)
    np.savez_compressed(f"{OUT}/film_frame_{int(done_ps):04d}ps.npz", X=P, box=B)
    open(f"{OUT}/film_state.xml", "w").write(mm.XmlSerializer.serialize(ctx.getState(getPositions=True, getVelocities=True, getParameters=True)))
    json.dump({"ps": done_ps}, open(f"{OUT}/film_checkpoint.json", "w"))
    seg = time.time() - t0; used = (time.time() - start) / 3600
    log(f"{done_ps:.0f} ps  E {st.getPotentialEnergy()}  density {mass*1.66054/V:.3f} g/cm3  segment {seg:.0f} s  used {used:.2f} h")
    if used + 1.2 * seg / 3600 > BUDGET_H:
        log("stopping: time budget. Rerun with this output attached to continue."); break
log("film MD finished" if done_ps >= TOTAL_PS - 1e-6 else "film MD paused")
