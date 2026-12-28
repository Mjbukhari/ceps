# 5_y6_film_final: paste ALL of this into ONE cell. Accelerator: GPU T4 x2. Internet ON. One run, about 7.5 hours.
# Inputs to attach: the dataset y6-film-mols (film_mols.json + y6pairs.py). y6-ceps-v2 is no longer needed.
# Then Save Version > Save & Run All (Commit). It stops by itself and saves everything finished in y6_film_final.zip.
# Each GPU: one film-pair TDDFT (the two tightest film pairs) -> TDDFT of its 2 molecules -> own orbitals of the
# tightest film molecules until the time budget.
BUDGET_H = 7.2

import glob, subprocess, sys, os, shutil, threading, time
import importlib.metadata as md
T0 = time.time()
old = sorted({d.metadata["Name"] for d in md.distributions() if (d.metadata["Name"] or "").lower().startswith("cupy")})
if old: subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", *old], check=True)
# Internet ON: install straight from pip, with the CUDA 12 runtime libraries (this Kaggle image ships CUDA 13)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyscf==2.15.1", "cupy-cuda12x==13.6.0", "fastrlock",
                "gpu4pyscf-cuda12x==1.9.4", "gpu4pyscf-libxc-cuda12x",
                "nvidia-cuda-runtime-cu12", "nvidia-cuda-nvrtc-cu12", "nvidia-cublas-cu12", "nvidia-cusolver-cu12",
                "nvidia-cusparse-cu12", "nvidia-cufft-cu12", "nvidia-curand-cu12"], check=True)
cuda_dirs = glob.glob("/usr/local/cuda*/lib64") + glob.glob("/usr/local/cuda*/targets/x86_64-linux/lib")
for sp in sys.path:
    if sp.endswith(("site-packages", "dist-packages")): cuda_dirs += glob.glob(os.path.join(sp, "nvidia", "*", "lib"))
os.environ["LD_LIBRARY_PATH"] = ":".join(cuda_dirs + [os.environ.get("LD_LIBRARY_PATH", "")])
r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True); print(r.stdout)
NDEV = max(1, sum(1 for l in r.stdout.splitlines() if l.startswith("GPU")))
os.chdir("/kaggle/working")
src = sorted(glob.glob("/kaggle/input/**/y6pairs.py", recursive=True)); assert src, "y6pairs.py not found: attach y6-film-mols"
shutil.copy(src[0], "/kaggle/working/y6pairs.py")
open("filmrun.py", "w").write(r'''
import sys, os, json, glob, time, traceback
import numpy as np
DEV, NDEV, BUDGET, T0 = int(os.environ["Y6_DEV"]), int(os.environ["Y6_NDEV"]), float(os.environ["Y6_BUDGET"]), float(os.environ["Y6_T0"])
OUT = "/kaggle/working"; ORB = f"{OUT}/results/film_orb"; os.makedirs(ORB, exist_ok=True)
logf = open(f"{OUT}/log_slot{DEV}.txt", "a")
def log(s):
    s = f"[slot {DEV}] {s}"; print(s, flush=True); logf.write(s + "\n"); logf.flush()
try:
    import cupy
    sys.path.insert(0, OUT); import y6pairs
    assert y6pairs.GPU, "GPU4PySCF did not load: set the accelerator to GPU T4 x2"
    from gpu4pyscf import dft as gdft
    from pyscf import gto
    f = sorted(glob.glob("/kaggle/input/**/film_mols.json", recursive=True)); assert f, "film_mols.json not found: attach y6-film-mols"
    data = json.load(open(f[0])); sym, cfg = data["sym"], data["cfg"]
    at = lambda s: [(a, tuple(x)) for a, x in zip(sym, data["xyz"][str(s)])]
    y6pairs.gather_previous(OUT, log=log)
    left = lambda: BUDGET - (time.time() - T0) / 3600
    # 1) film-pair TDDFT, one pair per GPU
    dim = [(f"dimer_{k}", at(a) + at(b), cfg["n_dimer_states"], dict(pair=k, mol_a=a, mol_b=b)) for k, (a, b) in data["film_pairs"].items()]
    y6pairs._loop(dim, "dimers", cfg, OUT, BUDGET, log, True, T0)
    # 2) TDDFT of the molecules of those pairs (needed to split the pair states into exciton and CT parts)
    tm = data["tda_mols"]; tm = [tm[0], tm[2], tm[1], tm[3]]        # GPU 0 gets its own pair's molecules, GPU 1 its own
    mono = [(f"mol_{s:05d}", at(s), cfg["n_mono_states"], dict(mol=s)) for s in tm]
    if left() > 0.6: y6pairs._loop(mono, "mono", cfg, OUT, BUDGET, log, True, T0)
    else: log("not enough time left for the monomer TDDFT")
    # 3) own orbitals (ground state only) of the tightest film molecules until the budget
    times = []
    for s in [s for s in data["order"] if s not in data["tda_mols"]][DEV::NDEV]:
        fn = f"{ORB}/orb_{s:04d}.npz"
        if os.path.exists(fn): continue
        if left() < (1.3 * max(times) / 3600 if times else 0.1):
            log(f"time budget reached before molecule {s}"); break
        t0 = time.time()
        mol = gto.M(atom=at(s), basis=cfg["basis"], verbose=0, max_memory=12000)
        mf = gdft.RKS(mol).density_fit(); mf.xc = cfg["xc"]; mf.omega = cfg["omega"]; mf.grids.level = cfg["grid_level"]
        mf.conv_tol = 1e-8; mf.max_cycle = 100; mf.init_guess = "minao"
        mf.kernel()
        if not mf.converged:
            log(f"molecule {s}: SCF not converged, second-order solver"); mf = mf.newton(); mf.kernel()
        g = lambda a: a.get() if hasattr(a, "get") else np.asarray(a)
        C, eps, occ = g(mf.mo_coeff), g(mf.mo_energy), g(mf.mo_occ) > 0
        h = int(occ.sum() - 1); S = mol.intor("int1e_ovlp"); lab = np.array([a for a, *_ in mol.ao_labels(fmt=False)])
        tq = lambda p, q: np.bincount(lab, 0.5 * (C[:, p] * (S @ C[:, q]) + C[:, q] * (S @ C[:, p])), mol.natm)
        o, v = [h - i for i in range(3)], [h + 1 + i for i in range(3)]
        np.savez_compressed(fn, QO=np.array([[tq(p, q) for q in o] for p in o], np.float32),
                            QV=np.array([[tq(p, q) for q in v] for p in v], np.float32),
                            eps=eps[h - 2:h + 4], converged=bool(mf.converged), seconds=time.time() - t0)
        times.append(time.time() - t0)
        log(f"molecule {s}: {times[-1]:.0f} s, gap {(eps[h+1]-eps[h])*27211.4:.0f} meV; {len(glob.glob(ORB + '/orb_*.npz'))} orbital sets done")
        del mf; cupy.get_default_memory_pool().free_all_blocks()
    log("finished")
except Exception:
    log("ERROR:\n" + traceback.format_exc()); raise
''')
def worker(dev):
    for attempt, chunk in enumerate(["4", "2", "1"]):     # a crash restarts with fewer TDA vectors per call; finished work is kept
        if BUDGET_H - (time.time() - T0) / 3600 < 0.2: return
        env = dict(os.environ, Y6_DEV=str(dev), Y6_NDEV=str(NDEV), Y6_CHUNK=chunk, Y6_BUDGET=str(BUDGET_H), Y6_T0=str(T0),
                   CUDA_VISIBLE_DEVICES=str(dev))
        p = subprocess.Popen([sys.executable, "-u", "filmrun.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in p.stdout: print(line, end="")
        p.wait(); print(f"[slot {dev}] attempt {attempt+1} exit code {p.returncode} (0 means OK)")
        if p.returncode == 0: return
threads = [threading.Thread(target=worker, args=(d,)) for d in range(NDEV)]
for t in threads: t.start()
for t in threads: t.join()
for d in glob.glob("/kaggle/working/results/scf"): shutil.rmtree(d, ignore_errors=True)   # restart files, not needed
shutil.make_archive("/kaggle/working/y6_film_final", "zip", "/kaggle/working", "results")
print("dimers:", sorted(os.listdir("/kaggle/working/results/dimers")) if os.path.isdir("/kaggle/working/results/dimers") else [])
print("monomers:", sorted(os.listdir("/kaggle/working/results/mono")) if os.path.isdir("/kaggle/working/results/mono") else [])
print("orbital sets:", len(glob.glob("/kaggle/working/results/film_orb/*.npz")), ". Send me y6_film_final.zip")
