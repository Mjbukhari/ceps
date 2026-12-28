# Kaggle CPU notebook, Internet ON. Add your dataset (with raw.zip or the raw folder, and y6_extract_pkg.zip). Run this one cell.
import subprocess, sys, os, glob, zipfile, shutil
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyscf"], check=True)
W = "/kaggle/working"; os.chdir(W)
pkg = glob.glob("/kaggle/input/**/y6_extract_pkg.zip", recursive=True)
if pkg: zipfile.ZipFile(pkg[0]).extractall(W)
else: shutil.copytree(glob.glob("/kaggle/input/**/y6-unity", recursive=True)[0], W + "/y6-unity", dirs_exist_ok=True)
# find the results folder: the one that holds raw/dimer
dimer = [d for d in glob.glob("/kaggle/input/**/dimer", recursive=True) if os.path.basename(os.path.dirname(d)) == "raw"]
if dimer: RES = os.path.dirname(os.path.dirname(dimer[0]))
else:
    rz = glob.glob("/kaggle/input/**/raw.zip", recursive=True)[0]
    os.makedirs(W + "/res", exist_ok=True); zipfile.ZipFile(rz).extractall(W + "/res")
    RES = os.path.dirname(os.path.dirname([d for d in glob.glob(W + "/res/**/dimer", recursive=True)][0]))
print("results folder:", RES, flush=True)
subprocess.run([sys.executable, W + "/y6-unity/extract_results.py", RES], check=True)
shutil.rmtree(W + "/res", ignore_errors=True)
print("Download /kaggle/working/y6-unity/y6_results_extract.zip from the Output panel and send it.")
