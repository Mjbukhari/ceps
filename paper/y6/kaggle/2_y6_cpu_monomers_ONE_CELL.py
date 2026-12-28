# 2_y6_cpu_monomers: paste ALL of this into ONE cell. Accelerator: None (CPU). Internet off.
# Inputs: the dataset with the wheels and pairs.json, plus the output of any earlier run of this notebook (it continues from it).
# Change only BATCH, then Save Version > Save & Run All (Commit).
# ===== the only line you change =====
BATCH = "1"
# ====================================
TIME_BUDGET_H = 11.0   # never starts a job that would not finish inside this
KIND = "cpu"

import glob, subprocess, sys, os, shutil, threading, time
import importlib.metadata as md
print("Python", sys.version.split()[0])
whl_dirs = sorted({os.path.dirname(p) for p in glob.glob('/kaggle/input/**/*.whl', recursive=True)})
print("wheel folders:", whl_dirs)
fl = sum([["--find-links", d] for d in whl_dirs], [])
pkgs = ["pyscf==2.15.1"]
if KIND == "gpu":
    old = sorted({d.metadata["Name"] for d in md.distributions() if (d.metadata["Name"] or "").lower().startswith("cupy")})
    print("removing:", old)
    if old:
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", *old], check=True)
    pkgs += ["cupy-cuda12x==13.6.0", "fastrlock", "gpu4pyscf-cuda12x==1.9.4", "gpu4pyscf-libxc-cuda12x"]
if whl_dirs:
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--force-reinstall", *fl, *pkgs], check=True)
else:   # only works with Internet on
    subprocess.run([sys.executable, "-m", "pip", "install", *pkgs], check=True)
NDEV = 1
if KIND == "gpu":
    subprocess.run(["nvidia-smi"])
    cuda_dirs = glob.glob("/usr/local/cuda*/lib64") + glob.glob("/usr/local/cuda*/targets/x86_64-linux/lib")
    for sp in sys.path:
        if sp.endswith(("site-packages", "dist-packages")):
            cuda_dirs += glob.glob(os.path.join(sp, "nvidia", "*", "lib"))
    os.environ["LD_LIBRARY_PATH"] = ":".join(cuda_dirs + [os.environ.get("LD_LIBRARY_PATH", "")])
    r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
    NDEV = max(1, sum(1 for l in r.stdout.splitlines() if l.startswith("GPU")))
print("GPUs:", NDEV if KIND == "gpu" else 0)

os.chdir("/kaggle/working")
open("y6pairs.py", "w").write('"""Y6 CEPS runs on Kaggle. GPU notebook: dimer TDA (GPU4PySCF). CPU notebook: monomer TDA (PySCF).\nResults layout (cumulative, resumable):  results/dimers/dimer_<pair>.npz, results/mono/mol_<id>.npz,\nresults/summary_<kind>.json. On a rerun, add earlier outputs as input: finished files are copied\nforward and skipped."""\nimport os, json, time, glob, shutil\nimport numpy as np\n\nHARTREE_TO_MEV = 27211.386245988\ntry:\n    import cupy\n    from gpu4pyscf import dft as gdft\n    GPU = True\nexcept Exception:\n    GPU = False\nfrom pyscf import gto, dft as cdft\n\n\ndef to_np(a):\n    if GPU and isinstance(a, cupy.ndarray):\n        return cupy.asnumpy(a)\n    return np.asarray(a)\n\n\ndef gather_previous(out, inputs="/kaggle/input", log=print):\n    """Copy finished result files from earlier runs (attached as inputs) into this run\'s output."""\n    n = 0\n    for sub in ("dimers", "mono", "scf", "summary"):\n        os.makedirs(f"{out}/results/{sub}", exist_ok=True)\n        for p in glob.glob(f"{inputs}/**/results/{sub}/*", recursive=True):\n            dst = f"{out}/results/{sub}/{os.path.basename(p)}"\n            if not os.path.exists(dst):\n                shutil.copy(p, dst); n += 1\n    log(f"copied {n} finished result file(s) from earlier runs")\n\n\ndef run_tda(atoms, cfg, nstates, log, use_gpu, chk=None):\n    t0 = time.time()\n    mol = gto.M(atom=atoms, basis=cfg["basis"], unit="Angstrom", verbose=cfg.get("verbose", 4),\n                max_memory=cfg.get("max_memory", 24000))\n    mf = (gdft if use_gpu else cdft).RKS(mol)\n    mf.xc = cfg["xc"]\n    if cfg.get("omega") is not None:\n        mf.omega = cfg["omega"]\n    mf.grids.level = cfg.get("grid_level", 2)\n    if cfg.get("density_fit", False):\n        mf = mf.density_fit()\n    mf.conv_tol = cfg.get("conv_tol", 1e-8); mf.max_cycle = 100\n    if chk:\n        if os.path.exists(chk):\n            mf.chkfile = chk; mf.init_guess = "chk"; log(f"  SCF restarts from saved orbitals {os.path.basename(chk)}")\n        else:\n            mf.chkfile = chk\n    e_scf = mf.kernel()\n    if not mf.converged:\n        log("  SCF not converged, second-order solver"); mf = mf.newton(); e_scf = mf.kernel()\n    t1 = time.time()\n    td = mf.TDA(); td.nstates = nstates; td.conv_tol = cfg.get("td_conv_tol", 1e-5); td.max_cycle = 200\n    chunk = int(os.environ.get("Y6_CHUNK", "4"))\n    _gv = td.gen_vind\n    def gen_vind_chunked(mf_=None):\n        vind, hdiag = _gv(mf_)\n        xp = cupy if use_gpu else np\n        def v(zs):\n            zs = xp.asarray(zs)\n            if zs.ndim == 1 or zs.shape[0] <= chunk:\n                return vind(zs)\n            return xp.concatenate([vind(zs[i:i + chunk]) for i in range(0, zs.shape[0], chunk)], axis=0)\n        return v, hdiag\n    td.gen_vind = gen_vind_chunked          # response built for at most `chunk` trial vectors at a time\n    log(f"  SCF done in {t1-t0:.0f} s; TDA with {nstates} states, {chunk} vectors per response call")\n    td.kernel(); t2 = time.time()\n    E = to_np(td.e)\n    X = np.array([to_np(xy[0]) for xy in td.xy])\n    X /= np.linalg.norm(X.reshape(len(X), -1), axis=1)[:, None, None]\n    try:\n        f = to_np(td.oscillator_strength())\n    except Exception:\n        f = np.full(len(E), np.nan)\n    out = dict(C=to_np(mf.mo_coeff), occ=to_np(mf.mo_occ) > 0, mo_energy=to_np(mf.mo_energy),\n               E=E, X=X.astype(np.float32), f=f, e_scf=float(e_scf), converged=bool(mf.converged),\n               td_converged=np.asarray(to_np(td.converged)), nao=mol.nao, t_scf=t1 - t0, t_td=t2 - t1,\n               atoms=json.dumps(atoms), cfg=json.dumps(cfg))\n    log(f"  nao {mol.nao}  SCF {t1-t0:.0f} s  TDA {t2-t1:.0f} s  E(eV) "\n        + " ".join(f"{e*27.2114:.3f}" for e in E) + "  f " + " ".join(f"{x:.2f}" for x in f))\n    del mf, td\n    if use_gpu:\n        cupy.get_default_memory_pool().free_all_blocks()\n    return out\n\n\ndef _loop(jobs, kind, cfg, out, budget_h, log, use_gpu, t_start=None):\n    """jobs: list of (name, atoms, nstates, meta). Skips finished, stops before overrunning budget."""\n    for sub in (kind, "scf", "summary"):\n        os.makedirs(f"{out}/results/{sub}", exist_ok=True)\n    dev, ndev = int(os.environ.get("Y6_DEV", "0")), int(os.environ.get("Y6_NDEV", "1"))\n    start, times = (t_start or time.time()), []\n    for name, atoms, nst, meta in jobs[dev::ndev]:\n        fn = f"{out}/results/{kind}/{name}.npz"\n        if os.path.exists(fn):\n            log(f"{name}: already done, skipped"); continue\n        used = (time.time() - start) / 3600\n        nxt = 1.15 * max(times) / 3600 if times else 0.0\n        if used + nxt > budget_h:\n            log(f"stopping before {name}: {used:.2f} h used, next needs about {nxt:.2f} h. "\n                "Rerun with this output attached as input to continue."); break\n        log(f"{name}  {meta}"); t0 = time.time()\n        res = run_tda(atoms, cfg, nst, log, use_gpu, chk=f"{out}/results/scf/{name}.chk")\n        np.savez_compressed(fn + ".tmp.npz", **res, meta=json.dumps(meta)); os.replace(fn + ".tmp.npz", fn)\n        dt = time.time() - t0; times.append(dt)\n        json.dump(dict(hours=round(dt / 3600, 3), E_eV=[round(e * 27.2114, 4) for e in res["E"]],\n                       f=[round(float(x), 3) for x in res["f"]], nao=int(res["nao"]), gpu=use_gpu, **meta),\n                  open(f"{out}/results/summary/{name}.json", "w"), indent=1)\n        log(f"{name}: done in {dt/3600:.2f} h")\n    mine = jobs[dev::ndev]\n    left = [n for n, *_ in mine if not os.path.exists(f"{out}/results/{kind}/{n}.npz")]\n    log(f"{kind} (GPU slot {dev}): {len(mine)-len(left)} of {len(mine)} done" + (f"; left: {left}" if left else "; batch complete"))\n    return left\n\n\ndef load_jobs(data, spec):\n    """spec = {"mono": [mol ids], "dimers": [pair ids]} -> (mono jobs, dimer jobs)."""\n    mols, cfg = data["molecules"], data["cfg"]\n    at = lambda m: [(s, tuple(x)) for s, x in mols[str(m)]]\n    mono = [(f"mol_{int(m):05d}", at(m), cfg["n_mono_states"], dict(mol=int(m))) for m in spec.get("mono", [])]\n    dim = []\n    for p in spec.get("dimers", []):\n        a, b = data["pairs"][p]["mol_a"], data["pairs"][p]["mol_b"]\n        dim.append((f"dimer_{p}", at(a) + at(b), cfg["n_dimer_states"], dict(pair=p, mol_a=a, mol_b=b)))\n    return mono, dim\n')
open("y6run.py", "w").write('"""Runs one batch in a fresh Python process (so no half-imported modules from earlier cells)."""\nimport sys, os, json, glob, time, shutil, traceback\nBATCH, KIND, TIME_BUDGET_H = sys.argv[1], sys.argv[2], float(sys.argv[3])\nOUT = "/kaggle/working"\nDEV = os.environ.get("Y6_DEV", "0")\nlogf = open(f"{OUT}/log_{KIND}_{BATCH}_slot{DEV}.txt", "a")\ndef log(s):\n    s = f"[slot {DEV}] {s}"\n    print(s, flush=True); logf.write(s + "\\n"); logf.flush()\ntry:\n    if KIND == "gpu":\n        import cupy, cupyx.scipy.sparse\n        log(f"cupy {cupy.__version__} from {os.path.dirname(cupy.__file__)}; GPUs {cupy.cuda.runtime.getDeviceCount()}")\n        import gpu4pyscf\n        from gpu4pyscf import dft as gdft\n        from gpu4pyscf.__config__ import num_devices\n        from pyscf import gto, dft as cdft\n        mol = gto.M(atom="O 0 0 0; H 0 .757 .587; H 0 -.757 .587", basis="6-31g", verbose=0)\n        es = []\n        for D in (cdft, gdft):\n            mf = D.RKS(mol); mf.xc = "camb3lyp"; mf.omega = 0.10; es.append(float(mf.kernel()))\n        log(f"water check CPU {es[0]:.8f}  GPU {es[1]:.8f}")\n        assert abs(es[0] - es[1]) < 1e-6, "GPU and CPU energies differ"\n        log(f"gpu4pyscf {gpu4pyscf.__version__} OK; GPUs used together: {num_devices}")\n    sys.path.insert(0, OUT)\n    import y6pairs\n    if KIND == "gpu":\n        assert y6pairs.GPU, "GPU4PySCF did not load: set the accelerator to GPU T4 x2"\n    pf = sorted(glob.glob(\'/kaggle/input/**/pairs.json\', recursive=True))\n    assert pf, "pairs.json not found: add the dataset that holds pairs.json"\n    data = json.load(open(pf[-1]))\n    spec = data[KIND][str(BATCH)]\n    cfg = dict(data["cfg"])\n    if KIND == "cpu":\n        cfg["density_fit"] = True\n    log(f"batch {KIND} {BATCH}: {spec}")\n    log(f"level {cfg}")\n    y6pairs.gather_previous(OUT, log=log)\n    mono, dim = y6pairs.load_jobs(data, spec)\n    T0 = time.time()\n    y6pairs._loop(mono, "mono", cfg, OUT, TIME_BUDGET_H, log, KIND == "gpu", T0)\n    y6pairs._loop(dim, "dimers", cfg, OUT, TIME_BUDGET_H, log, KIND == "gpu", T0)\n    log("finished")\nexcept Exception:\n    log("FIRST ERROR:\\n" + traceback.format_exc())\n    raise\n')

# one worker per GPU, each on its own GPU with its own share of the batch (two pairs run at the same time on T4 x2).
# If a worker crashes, it is restarted (up to 3 times) with fewer trial vectors per response call; finished jobs and
# converged SCF orbitals are kept, so a restart costs only a few SCF cycles.
T0 = time.time()
def worker(dev):
    for attempt, chunk in enumerate(["4", "2", "1"]):
        env = os.environ.copy()
        env.update(Y6_DEV=str(dev), Y6_NDEV=str(NDEV), Y6_CHUNK=chunk)
        if KIND == "gpu":
            env["CUDA_VISIBLE_DEVICES"] = str(dev)
        left_h = TIME_BUDGET_H - (time.time() - T0) / 3600
        if left_h < 0.5:
            print(f"[slot {dev}] no time left for a restart"); return
        p = subprocess.Popen([sys.executable, "-u", "y6run.py", str(BATCH), KIND, f"{left_h:.2f}"],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in p.stdout:
            print(line, end="")
        p.wait()
        print(f"[slot {dev}] attempt {attempt+1} exit code {p.returncode} (0 means OK)")
        if p.returncode == 0:
            return
threads = [threading.Thread(target=worker, args=(d,)) for d in range(NDEV)]
for t in threads: t.start()
for t in threads: t.join()
if os.path.isdir("/kaggle/working/results"):
    shutil.make_archive(f"/kaggle/working/y6_{KIND}_{BATCH}_results", "zip", "/kaggle/working", "results")
done = sorted(os.listdir("/kaggle/working/results/dimers" if KIND == "gpu" else "/kaggle/working/results/mono"))
print("finished files:", done)
