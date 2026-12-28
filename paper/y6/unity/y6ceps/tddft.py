"""GPU worker: takes jobs from the queue one at a time, runs CAM-B3LYP TDA with GPU4PySCF, keeps every piece of data.

Each finished job writes results/raw/<kind>/<name>.npz (written to a temporary name first, then renamed, so a killed job
never leaves a half file), its SCF checkpoint results/chk/<name>.chk and its log results/logs/<name>.log.
Run as:  python -m y6ceps.tddft --worker      (Y6_CPU=1 runs the same code on the CPU, for tests)
"""
import os, sys, json, time, socket, traceback, argparse
import numpy as np

HARTREE_TO_MEV = 27211.386245988
ROOT = os.environ.get("Y6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import settings as S
from y6ceps import jobs as Q

USE_GPU = os.environ.get("Y6_CPU", "0") != "1"
if USE_GPU:
    import cupy
    from gpu4pyscf import dft as XDFT
else:
    from pyscf import dft as XDFT
from pyscf import gto, lib


def g(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def atom_sum(mol, v):
    """Sum an AO-indexed vector onto atoms."""
    lab = np.array([a for a, *_ in mol.ao_labels(fmt=False)])
    return np.bincount(lab, v, mol.natm)


def analyse(mol, mf, td, nstates):
    """Everything later analyses may need, computed on the CPU from the converged SCF and TDA."""
    C, eps, occ = g(mf.mo_coeff), g(mf.mo_energy), g(mf.mo_occ) > 0
    Co, Cv = C[:, occ], C[:, ~occ]
    E = g(td.e)
    X = np.array([g(xy[0]) for xy in td.xy])
    X /= np.linalg.norm(X.reshape(len(X), -1), axis=1)[:, None, None]           # TDA: X normalized, Y = 0
    S_ = mol.intor("int1e_ovlp"); w, U = np.linalg.eigh(S_); Sh = (U * np.sqrt(w)) @ U.T
    dm = 2 * Co @ Co.T
    zq = mol.atom_charges().astype(float)
    mull = zq - atom_sum(mol, np.einsum("ij,ji->i", dm, S_))
    low = zq - atom_sum(mol, np.diag(Sh @ dm @ Sh))
    r = mol.intor("int1e_r"); rov = np.einsum("pi,xpq,qa->xia", Co, r, Cv)
    tdip = np.sqrt(2) * np.einsum("xia,kia->kx", rov, X)                        # transition dipoles (a.u.)
    f = 2.0 / 3.0 * E * (tdip ** 2).sum(1)                                        # oscillator strengths
    tq, dq = [], []
    for k in range(len(E)):
        T = np.sqrt(2) * Co @ X[k] @ Cv.T
        tq.append(atom_sum(mol, np.diag(Sh @ T @ Sh)))                            # Lowdin transition charges
        D = Cv @ (X[k].T @ X[k]) @ Cv.T - Co @ (X[k] @ X[k].T) @ Co.T
        dq.append(-atom_sum(mol, np.diag(Sh @ D @ Sh)))                          # Lowdin charge change on excitation
    h = int(occ.sum()) - 1
    fr = list(range(max(0, h - 5), min(len(eps), h + 7)))                         # HOMO-5 .. LUMO+5
    frontier = np.array([atom_sum(mol, (Sh @ C[:, p]) ** 2) for p in fr])
    gdip = -np.einsum("xij,ji->x", r, dm) + (zq[:, None] * mol.atom_coords()).sum(0)   # ground-state dipole (a.u.)
    return dict(C=C, mo_energy=eps, occ=occ, dm_ao=dm.astype(np.float32), E=E, X=X.astype(np.float32), Y_note="TDA: Y = 0",
                f=f, transition_dipole=tdip, mulliken_charges=mull, lowdin_charges=low,
                transition_charges_lowdin=np.array(tq), excitation_charge_change_lowdin=np.array(dq),
                frontier_orbitals=np.array(fr), frontier_lowdin_pop=frontier, ground_dipole=gdip,
                atom_coords_bohr=mol.atom_coords(), atom_symbols=np.array([mol.atom_symbol(i) for i in range(mol.natm)]))


def run(job, out):
    name, kind = job["name"], job["kind"]
    for sub in ("raw/" + kind, "chk", "logs"):
        os.makedirs(f"{out}/{sub}", exist_ok=True)
    fn = f"{out}/raw/{kind}/{name}.npz"
    if os.path.exists(fn):
        return dict(skipped=True)
    t0 = time.time()
    mol = gto.M(atom=[(s, tuple(x)) for s, x in job["atoms"]], basis=S.BASIS, unit="Angstrom", verbose=4,
                max_memory=int(S.MEM_PER_GPU_GB * 700), output=f"{out}/logs/{name}.log")
    mf = XDFT.RKS(mol); mf.xc = S.XC; mf.omega = S.OMEGA; mf.grids.level = S.GRID_LEVEL
    if S.DENSITY_FIT: mf = mf.density_fit()
    mf.conv_tol = S.CONV_TOL; mf.max_cycle = 100
    chk = f"{out}/chk/{name}.chk"; mf.chkfile = chk
    if os.path.exists(chk):
        mf.init_guess = "chk"
    e_scf = mf.kernel()
    if not mf.converged:
        mf = mf.newton(); e_scf = mf.kernel()
    t1 = time.time()
    td = mf.TDA(); td.nstates = job["nstates"]; td.conv_tol = S.TD_CONV_TOL; td.max_cycle = 200
    td.kernel(); t2 = time.time()
    res = analyse(mol, mf, td, job["nstates"])
    res.update(e_scf=float(e_scf), converged=bool(mf.converged), td_converged=np.asarray(g(td.converged)), nao=mol.nao,
               t_scf=t1 - t0, t_td=t2 - t1, seconds=time.time() - t0, host=socket.gethostname(),
               gpu=os.environ.get("CUDA_VISIBLE_DEVICES", "cpu" if not USE_GPU else "?"),
               atoms=json.dumps(job["atoms"]), job=json.dumps({k: v for k, v in job.items() if k != "atoms"}),
               settings=json.dumps(dict(xc=S.XC, omega=S.OMEGA, basis=S.BASIS, grid=S.GRID_LEVEL, conv_tol=S.CONV_TOL,
                                        td_conv_tol=S.TD_CONV_TOL, density_fit=S.DENSITY_FIT)))
    np.savez_compressed(fn + ".tmp.npz", **res); os.replace(fn + ".tmp.npz", fn)
    with open(f"{out}/logs/{name}.log", "a") as fh:
        fh.write(f"\nRESULT {name} nao {mol.nao} SCF {t1-t0:.0f} s TDA {t2-t1:.0f} s E(eV) "
                 + " ".join(f"{e*27.2114:.4f}" for e in res["E"]) + "\n")
    del mf, td
    if USE_GPU: cupy.get_default_memory_pool().free_all_blocks()
    return dict(seconds=res["seconds"], E_meV=(res["E"] * HARTREE_TO_MEV).round(2).tolist())


def worker(out, deadline_h):
    t_start = time.time(); me = f"{socket.gethostname()}_{os.environ.get('SLURM_JOB_ID', os.getpid())}_{os.environ.get('SLURM_ARRAY_TASK_ID', 0)}"
    longest = {"mono": 0.0, "dimer": 0.0}
    while True:
        left = deadline_h * 3600 - (time.time() - t_start)
        job = Q.claim(me, max_seconds=left, longest=longest)
        if job is None:
            print(f"[{me}] no job left that fits, stopping", flush=True); return
        print(f"[{me}] start {job['name']}", flush=True)
        try:
            r = run(job, out); Q.finish(job, me, r)
            if "seconds" in r: longest[job["kind"]] = max(longest[job["kind"]], r["seconds"])
            print(f"[{me}] done {job['name']} {r}", flush=True)
        except Exception:
            Q.fail(job, me, traceback.format_exc()); print(f"[{me}] FAILED {job['name']}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--worker", action="store_true"); ap.add_argument("--hours", type=float, default=S.GPU_WORKER_HOURS - 0.5)
    a = ap.parse_args()
    if a.worker: worker(Q.RESULTS, a.hours)
