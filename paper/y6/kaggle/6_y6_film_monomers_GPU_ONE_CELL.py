# 6_y6_film_monomers: paste ALL of this into ONE cell. Accelerator: GPU T4 x2. Same inputs as last time:
# y6-ceps-v2 (wheels) and y6-film-mols. Save Version > Save & Run All. Stops by itself after about 1.5 h.
# Every result is printed to the log the moment it finishes, so nothing is lost if the run is stopped.
BUDGET_H = 1.45
MOLS = [3993, 3992, 1934, 1923, 2137, 2136, 3368, 3369]     # molecules of the next tightest film pairs

import glob, subprocess, sys, os, shutil, threading, time
import importlib.metadata as md
T0 = time.time()
whl_dirs = sorted({os.path.dirname(p) for p in glob.glob('/kaggle/input/**/*.whl', recursive=True)})
fl = sum([["--find-links", d] for d in whl_dirs], [])
old = sorted({d.metadata["Name"] for d in md.distributions() if (d.metadata["Name"] or "").lower().startswith("cupy")})
if old: subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", *old], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--force-reinstall", *fl,
                "pyscf==2.15.1", "cupy-cuda12x==13.6.0", "fastrlock", "gpu4pyscf-cuda12x==1.9.4", "gpu4pyscf-libxc-cuda12x"], check=True)
cuda_dirs = glob.glob("/usr/local/cuda*/lib64") + glob.glob("/usr/local/cuda*/targets/x86_64-linux/lib")
for sp in sys.path:
    if sp.endswith(("site-packages", "dist-packages")): cuda_dirs += glob.glob(os.path.join(sp, "nvidia", "*", "lib"))
os.environ["LD_LIBRARY_PATH"] = ":".join(cuda_dirs + [os.environ.get("LD_LIBRARY_PATH", "")])
r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True); print(r.stdout)
NDEV = max(1, sum(1 for l in r.stdout.splitlines() if l.startswith("GPU")))
os.chdir("/kaggle/working")
shutil.copy(sorted(glob.glob("/kaggle/input/**/y6pairs.py", recursive=True))[0], "/kaggle/working/y6pairs.py")
open("monorun.py", "w").write(r'''
import sys, os, json, glob, time, traceback
import numpy as np
DEV, NDEV, BUDGET, T0 = int(os.environ["Y6_DEV"]), int(os.environ["Y6_NDEV"]), float(os.environ["Y6_BUDGET"]), float(os.environ["Y6_T0"])
MOLS = json.loads(os.environ["Y6_MOLS"]); OUT = "/kaggle/working/results/mono"; os.makedirs(OUT, exist_ok=True)
def log(s): print(f"[slot {DEV}] {s}", flush=True)
try:
    sys.path.insert(0, "/kaggle/working"); import y6pairs
    data = json.load(open(sorted(glob.glob("/kaggle/input/**/film_mols.json", recursive=True))[0])); sym, cfg = data["sym"], data["cfg"]
    for s in MOLS[DEV::NDEV]:
        if BUDGET - (time.time() - T0) / 3600 < 0.42:
            log(f"stopping before molecule {s}: not enough time left"); break
        res = y6pairs.run_tda([(a, tuple(x)) for a, x in zip(sym, data["xyz"][str(s)])], cfg, cfg["n_mono_states"], log, True)
        h = int(res["occ"].sum() - 1); e = res["mo_energy"]
        log("RESULT mol %d  E(eV) %s  f %s  gap(meV) %.0f" % (s, " ".join(f"{x*27.2114:.4f}" for x in res["E"]),
            " ".join(f"{x:.3f}" for x in res["f"]), (e[h+1] - e[h]) * 27211.4))
        np.savez_compressed(f"{OUT}/mol_{s:05d}.npz", **res)
except Exception:
    log("ERROR:\n" + traceback.format_exc()); raise
''')
def worker(dev):
    env = dict(os.environ, Y6_DEV=str(dev), Y6_NDEV=str(NDEV), Y6_BUDGET=str(BUDGET_H), Y6_T0=str(T0), Y6_MOLS=str(MOLS),
               CUDA_VISIBLE_DEVICES=str(dev))
    p = subprocess.Popen([sys.executable, "-u", "monorun.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    for line in p.stdout: print(line, end="")
    p.wait()
threads = [threading.Thread(target=worker, args=(d,)) for d in range(NDEV)]
for t in threads: t.start()
for t in threads: t.join()
shutil.make_archive("/kaggle/working/y6_film_monomers", "zip", "/kaggle/working", "results")
print("done. The RESULT lines above are all I need; the zip is a bonus.")
