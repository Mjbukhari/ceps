"""Y6 CEPS runs on Kaggle. GPU notebook: dimer TDA (GPU4PySCF). CPU notebook: monomer TDA (PySCF).
Results layout (cumulative, resumable):  results/dimers/dimer_<pair>.npz, results/mono/mol_<id>.npz,
results/summary_<kind>.json. On a rerun, add earlier outputs as input: finished files are copied
forward and skipped."""
import os, json, time, glob, shutil
import numpy as np

HARTREE_TO_MEV = 27211.386245988
try:
    import cupy
    from gpu4pyscf import dft as gdft
    GPU = True
except Exception:
    GPU = False
from pyscf import gto, dft as cdft


def to_np(a):
    if GPU and isinstance(a, cupy.ndarray):
        return cupy.asnumpy(a)
    return np.asarray(a)


def gather_previous(out, inputs="/kaggle/input", log=print):
    """Copy finished result files from earlier runs (attached as inputs) into this run's output."""
    n = 0
    for sub in ("dimers", "mono", "scf", "summary"):
        os.makedirs(f"{out}/results/{sub}", exist_ok=True)
        for p in glob.glob(f"{inputs}/**/results/{sub}/*", recursive=True):
            dst = f"{out}/results/{sub}/{os.path.basename(p)}"
            if not os.path.exists(dst):
                shutil.copy(p, dst); n += 1
    log(f"copied {n} finished result file(s) from earlier runs")


def run_tda(atoms, cfg, nstates, log, use_gpu, chk=None):
    t0 = time.time()
    mol = gto.M(atom=atoms, basis=cfg["basis"], unit="Angstrom", verbose=cfg.get("verbose", 4),
                max_memory=cfg.get("max_memory", 24000))
    mf = (gdft if use_gpu else cdft).RKS(mol)
    mf.xc = cfg["xc"]
    if cfg.get("omega") is not None:
        mf.omega = cfg["omega"]
    mf.grids.level = cfg.get("grid_level", 2)
    if cfg.get("density_fit", False):
        mf = mf.density_fit()
    mf.conv_tol = cfg.get("conv_tol", 1e-8); mf.max_cycle = 100
    if chk:
        if os.path.exists(chk):
            mf.chkfile = chk; mf.init_guess = "chk"; log(f"  SCF restarts from saved orbitals {os.path.basename(chk)}")
        else:
            mf.chkfile = chk
    e_scf = mf.kernel()
    if not mf.converged:
        log("  SCF not converged, second-order solver"); mf = mf.newton(); e_scf = mf.kernel()
    t1 = time.time()
    td = mf.TDA(); td.nstates = nstates; td.conv_tol = cfg.get("td_conv_tol", 1e-5); td.max_cycle = 200
    chunk = int(os.environ.get("Y6_CHUNK", "4"))
    _gv = td.gen_vind
    def gen_vind_chunked(mf_=None):
        vind, hdiag = _gv(mf_)
        xp = cupy if use_gpu else np
        def v(zs):
            zs = xp.asarray(zs)
            if zs.ndim == 1 or zs.shape[0] <= chunk:
                return vind(zs)
            return xp.concatenate([vind(zs[i:i + chunk]) for i in range(0, zs.shape[0], chunk)], axis=0)
        return v, hdiag
    td.gen_vind = gen_vind_chunked          # response built for at most `chunk` trial vectors at a time
    log(f"  SCF done in {t1-t0:.0f} s; TDA with {nstates} states, {chunk} vectors per response call")
    td.kernel(); t2 = time.time()
    E = to_np(td.e)
    X = np.array([to_np(xy[0]) for xy in td.xy])
    X /= np.linalg.norm(X.reshape(len(X), -1), axis=1)[:, None, None]
    try:
        f = to_np(td.oscillator_strength())
    except Exception:
        f = np.full(len(E), np.nan)
    out = dict(C=to_np(mf.mo_coeff), occ=to_np(mf.mo_occ) > 0, mo_energy=to_np(mf.mo_energy),
               E=E, X=X.astype(np.float32), f=f, e_scf=float(e_scf), converged=bool(mf.converged),
               td_converged=np.asarray(to_np(td.converged)), nao=mol.nao, t_scf=t1 - t0, t_td=t2 - t1,
               atoms=json.dumps(atoms), cfg=json.dumps(cfg))
    log(f"  nao {mol.nao}  SCF {t1-t0:.0f} s  TDA {t2-t1:.0f} s  E(eV) "
        + " ".join(f"{e*27.2114:.3f}" for e in E) + "  f " + " ".join(f"{x:.2f}" for x in f))
    del mf, td
    if use_gpu:
        cupy.get_default_memory_pool().free_all_blocks()
    return out


def _loop(jobs, kind, cfg, out, budget_h, log, use_gpu, t_start=None):
    """jobs: list of (name, atoms, nstates, meta). Skips finished, stops before overrunning budget."""
    for sub in (kind, "scf", "summary"):
        os.makedirs(f"{out}/results/{sub}", exist_ok=True)
    dev, ndev = int(os.environ.get("Y6_DEV", "0")), int(os.environ.get("Y6_NDEV", "1"))
    start, times = (t_start or time.time()), []
    for name, atoms, nst, meta in jobs[dev::ndev]:
        fn = f"{out}/results/{kind}/{name}.npz"
        if os.path.exists(fn):
            log(f"{name}: already done, skipped"); continue
        used = (time.time() - start) / 3600
        nxt = 1.15 * max(times) / 3600 if times else 0.0
        if used + nxt > budget_h:
            log(f"stopping before {name}: {used:.2f} h used, next needs about {nxt:.2f} h. "
                "Rerun with this output attached as input to continue."); break
        log(f"{name}  {meta}"); t0 = time.time()
        res = run_tda(atoms, cfg, nst, log, use_gpu, chk=f"{out}/results/scf/{name}.chk")
        np.savez_compressed(fn + ".tmp.npz", **res, meta=json.dumps(meta)); os.replace(fn + ".tmp.npz", fn)
        dt = time.time() - t0; times.append(dt)
        json.dump(dict(hours=round(dt / 3600, 3), E_eV=[round(e * 27.2114, 4) for e in res["E"]],
                       f=[round(float(x), 3) for x in res["f"]], nao=int(res["nao"]), gpu=use_gpu, **meta),
                  open(f"{out}/results/summary/{name}.json", "w"), indent=1)
        log(f"{name}: done in {dt/3600:.2f} h")
    mine = jobs[dev::ndev]
    left = [n for n, *_ in mine if not os.path.exists(f"{out}/results/{kind}/{n}.npz")]
    log(f"{kind} (GPU slot {dev}): {len(mine)-len(left)} of {len(mine)} done" + (f"; left: {left}" if left else "; batch complete"))
    return left


def load_jobs(data, spec):
    """spec = {"mono": [mol ids], "dimers": [pair ids]} -> (mono jobs, dimer jobs)."""
    mols, cfg = data["molecules"], data["cfg"]
    at = lambda m: [(s, tuple(x)) for s, x in mols[str(m)]]
    mono = [(f"mol_{int(m):05d}", at(m), cfg["n_mono_states"], dict(mol=int(m))) for m in spec.get("mono", [])]
    dim = []
    for p in spec.get("dimers", []):
        a, b = data["pairs"][p]["mol_a"], data["pairs"][p]["mol_b"]
        dim.append((f"dimer_{p}", at(a) + at(b), cfg["n_dimer_states"], dict(pair=p, mol_a=a, mol_b=b)))
    return mono, dim
