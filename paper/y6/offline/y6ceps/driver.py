"""The CEPS loop for the Y6 film: certify, pick, compute (GPU workers), insert, certify again, until the certificate says stop.

Run inside a CPU SLURM job:   python -m y6ceps.driver            (resumes from results/ if it was stopped)
Test without a cluster:       Y6_LOCAL=1 python -m y6ceps.driver  (runs the worker in this process)
"""
import os, sys, json, time, glob, csv, hashlib, subprocess, shutil, datetime
import numpy as np

ROOT = os.environ.get("Y6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import settings as S
from y6ceps import jobs as Q, film as FM, diab as DB
from y6ceps.model import certify_v8 as C

R = Q.RESULTS
H2MEV = 27211.386245988
for d in ("rounds", "processed", "raw/mono", "raw/dimer", "logs", "chk", "slurm"):
    os.makedirs(os.path.join(R, d), exist_ok=True)


def log(msg):
    line = f"{datetime.datetime.now().isoformat(timespec='seconds')}  {msg}"
    print(line, flush=True); open(os.path.join(R, "driver.log"), "a").write(line + "\n")


# ---------------- inputs ----------------
FILM_M = json.load(open(os.path.join(ROOT, "inputs", "film_mols.json")))
CRYS = json.load(open(os.path.join(ROOT, "inputs", "crystal_pairs.json")))
CREF = json.load(open(os.path.join(ROOT, "inputs", "crystal_reference_meV.json")))
_D = np.load(os.path.join(ROOT, "y6ceps", "model", "film4_feats.npz"), allow_pickle=True)
FILM = dict(F=_D["F"], keys=_D["keys"], pairs=_D["pairs"], Cw=_D["Cw"], imgs=_D["imgs"],
            tw=np.load(os.path.join(ROOT, "y6ceps", "model", "film4_twist.npy")))
P = FILM["pairs"]; SYM = FILM_M["sym"]


def film_atoms(m, shift=None):
    x = np.array(FILM_M["xyz"][str(m)], float)
    if shift is not None: x = x + shift
    return [[s, [float(v) for v in p]] for s, p in zip(SYM, x)]


def crystal_atoms(m):
    return [[s, [float(v) for v in x]] for s, x in CRYS["molecules"][str(m)]]


def mono_job(m, prio=5):
    return dict(name=f"fmol_{m:05d}", kind="mono", atoms=film_atoms(m), nstates=S.N_MONO_STATES, priority=prio,
                meta=dict(film_molecule=int(m)))


def pair_job(n, prio=1):
    i, j, im = int(P[n, 0]), int(P[n, 1]), int(P[n, 2])
    return dict(name=f"fpair_{n:05d}", kind="dimer", atoms=film_atoms(i) + film_atoms(j, FILM["imgs"][im]),
                nstates=S.N_DIMER_STATES, priority=prio,
                meta=dict(film_pair=int(n), mol_a=i, mol_b=j, image=im, min_heavy_dist=float(P[n, 3]), com_dist=float(P[n, 4])))


def crystal_jobs():
    out = []
    for m in (1, 2, 3, 4):
        out.append(dict(name=f"cmol_{m:05d}", kind="mono", atoms=crystal_atoms(m), nstates=S.N_MONO_STATES, priority=1,
                        meta=dict(crystal_molecule=m)))
    for p, v in sorted(CRYS["pairs"].items()):
        out.append(dict(name=f"cpair_{p}", kind="dimer", atoms=crystal_atoms(v["mol_a"]) + crystal_atoms(v["mol_b"]),
                        nstates=S.N_DIMER_STATES, priority=3, meta=dict(crystal_pair=p, mol_a=v["mol_a"], mol_b=v["mol_b"])))
    return out


# ---------------- ingest finished calculations ----------------
def model_dipoles(m):
    XA = np.array([x for _, x in C.PL.place(FILM["Cw"][m])[0]])
    return [C.DQ[k] @ XA for k in (0, 1)]


def raw(kind, name):
    p = os.path.join(R, "raw", kind, name + ".npz")
    return DB.load(p) if os.path.exists(p) else None


def ingest():
    mono_p, blk_p = os.path.join(R, "processed", "film_monomers.json"), os.path.join(R, "processed", "film_pair_blocks.json")
    mono = {int(k): v for k, v in json.load(open(mono_p)).items()} if os.path.exists(mono_p) else {}
    blocks = {int(k): v for k, v in json.load(open(blk_p)).items()} if os.path.exists(blk_p) else {}
    for p in sorted(glob.glob(os.path.join(R, "raw", "mono", "fmol_*.npz"))):
        m = int(os.path.basename(p)[5:10])
        if m in mono: continue
        d = DB.load(p); E = (d["E"][:2] * H2MEV).tolist(); sg, cs = DB.le_sign(d, model_dipoles(m))
        mono[m] = dict(E=E, sign=sg, dipole_cos=cs, f=d["f"][:2].tolist(), seconds=float(d["seconds"]))
    for p in sorted(glob.glob(os.path.join(R, "raw", "dimer", "fpair_*.npz"))):
        n = int(os.path.basename(p)[6:11]); i, j = int(P[n, 0]), int(P[n, 1])
        if n in blocks or i not in mono or j not in mono: continue
        dd, A, B = DB.load(p), raw("mono", f"fmol_{i:05d}"), raw("mono", f"fmol_{j:05d}")
        H, cap, Dm, ov = DB.diabatize(dd, A, B, S.BASIS, 2, S.CAP_MIN_LE, S.CAP_MIN_CT)
        sgn = np.array(mono[i]["sign"] + mono[j]["sign"] + [1, 1], float)
        Hf = H * np.outer(sgn, sgn)
        blocks[n] = dict(H=np.where(np.isnan(Hf), None, Hf).tolist(), cap=cap.tolist(), E_dimer_meV=(dd["E"] * H2MEV).tolist(),
                         f_dimer=dd["f"].tolist(), mol_a=i, mol_b=j, seconds=float(dd["seconds"]))
        np.savez_compressed(os.path.join(R, "processed", f"diab_fpair_{n:05d}.npz"), H_monomer_gauge=H, H_film_gauge=Hf, cap=cap,
                            diabats_in_state_basis=Dm, reference_overlap=ov, signs=sgn)
    json.dump({str(k): v for k, v in mono.items()}, open(mono_p, "w"), indent=1)
    json.dump({str(k): v for k, v in blocks.items()}, open(blk_p, "w"), indent=1)
    return mono, {k: dict(H=np.array([[np.nan if x is None else x for x in r] for r in v["H"]]), cap=v["cap"]) for k, v in blocks.items()}


def crystal_check():
    """Compare the rerun crystal calculations with the paper's stored values and diabatize the crystal pairs."""
    out = dict(monomers={}, pairs={})
    for m in (1, 2, 3, 4):
        d = raw("mono", f"cmol_{m:05d}")
        if d is None: continue
        new = (d["E"] * H2MEV).tolist(); old = CREF["mono"].get(f"mol_{m:05d}")
        out["monomers"][m] = dict(E_meV=new, paper_E_meV=old, max_diff_meV=float(np.max(np.abs(np.array(new[:len(old)]) - old))) if old else None)
    for p, v in sorted(CRYS["pairs"].items()):
        d = raw("dimer", f"cpair_{p}")
        base = lambda m: int(CRYS["molecule_info"][str(m)].get("same_as", m))
        A, B = raw("mono", f"cmol_{base(v['mol_a']):05d}"), raw("mono", f"cmol_{base(v['mol_b']):05d}")
        if d is None or A is None or B is None: continue
        new = (d["E"] * H2MEV).tolist(); old = CREF["dimers"].get(f"dimer_{p}"); k = min(len(new), len(old)) if old else 0
        H, cap, Dm, ov = DB.diabatize(d, A, B, S.BASIS, 2, S.CAP_MIN_LE, S.CAP_MIN_CT)
        out["pairs"][p] = dict(E_meV=new, paper_E_meV=old, max_diff_meV=float(np.max(np.abs(np.array(new[:k]) - old[:k]))) if old else None,
                               H_meV=np.where(np.isnan(H), None, H).tolist(), cap=cap.tolist())
    diffs = [x["max_diff_meV"] for g in ("monomers", "pairs") for x in out[g].values() if x.get("max_diff_meV") is not None]
    out["summary"] = dict(n=len(diffs), max_diff_meV=max(diffs) if diffs else None,
                          note="state energies of the same calculations as in the paper; differences above 2 meV mean the software "
                               "or settings changed and the element models should be refit before the numbers are used")
    json.dump(out, open(os.path.join(R, "processed", "crystal_check.json"), "w"), indent=1)
    return out


# ---------------- GPU rounds ----------------
def gpu_hours():
    t = 0.0
    for p in glob.glob(os.path.join(Q.QD, "done", "*.json")):
        t += json.load(open(p)).get("result", {}).get("seconds", 0.0)
    return t / 3600


def run_workers():
    todo = Q.pending()
    if not todo: return
    if os.environ.get("Y6_LOCAL") == "1":
        from y6ceps import tddft
        tddft.worker(R, 1e6); return
    n = min(S.N_GPU_WORKERS, len(todo))
    script = os.path.join(R, "slurm", "gpu_worker.sbatch")
    open(script, "w").write(f"""#!/bin/bash
#SBATCH --job-name=y6-tddft
#SBATCH --partition={S.GPU_PARTITION}
#SBATCH --constraint={S.GPU_CONSTRAINT}
#SBATCH --gpus=1
#SBATCH --cpus-per-task={S.CPUS_PER_GPU}
#SBATCH --mem={S.MEM_PER_GPU_GB}G
#SBATCH --time={int(S.GPU_WORKER_HOURS)}:00:00
#SBATCH --output={R}/slurm/worker_%A_%a.out
source "{ROOT}/env.sh"
export Y6_ROOT="{ROOT}" Y6_RESULTS="{R}" OMP_NUM_THREADS={S.CPUS_PER_GPU}
cd "{ROOT}"
python -u -m y6ceps.tddft --worker --hours {S.GPU_WORKER_HOURS - 0.5}
""")
    log(f"submitting {n} GPU workers for {len(todo)} jobs")
    r = subprocess.run(["sbatch", "--wait", f"--array=0-{n-1}", script], capture_output=True, text=True)
    log(f"GPU workers finished: {r.stdout.strip()} {r.stderr.strip()[-500:]}")


# ---------------- one round ----------------
HD0 = None
def window(s):
    if S.STOP_WINDOW == "residual": return s["residual_meV"]
    if S.STOP_WINDOW == "first_order": return s["first_order_meV"]
    kt = s["kato_temple_window"]; return (kt[1] - kt[0]) / 2 if kt else float("inf")


def clean(c):
    return {k: v for k, v in c.items() if k not in ("eigvecs", "eigvals")}


def write_timeline(row):
    p = os.path.join(R, "timeline.csv"); new = not os.path.exists(p)
    with open(p, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row)); w.writeheader() if new else None; w.writerow(row)


def main():
    state_p = os.path.join(R, "state.json")
    st = json.load(open(state_p)) if os.path.exists(state_p) else dict(round=0, started=time.time(), stop=None)
    shutil.copy(os.path.join(ROOT, "settings.py"), os.path.join(R, "settings_used.py"))
    if os.environ.get("Y6_LOCAL") != "1":                     # after a restart, let GPU workers from before finish first
        while subprocess.run(["squeue", "--me", "-h", "--name=y6-tddft"], capture_output=True, text=True).stdout.strip():
            log("GPU workers from an earlier driver are still running; waiting"); time.sleep(300)
    n_stale = Q.requeue_stale()
    if n_stale: log(f"put {n_stale} interrupted jobs back in the queue")
    stalls = 0
    while st["stop"] is None:
        if Q.pending():                                         # finish what is queued (also after a restart)
            n0 = len(glob.glob(os.path.join(Q.QD, "done", "*.json")))
            run_workers(); Q.requeue_stale()
            stalls = stalls + 1 if len(glob.glob(os.path.join(Q.QD, "done", "*.json"))) == n0 else 0
            if stalls >= 2:
                st["stop"] = "GPU jobs finished nothing twice in a row: see results/slurm/worker_*.out"
                json.dump(st, open(state_p, "w"), indent=1); log("STOP: " + st["stop"]); break
        mono, blocks = ingest()
        cc = crystal_check() if S.RECHECK_CRYSTAL else None
        global HD0
        if HD0 is None: HD0 = FM.build(FILM, {}, {}, S)                      # the pure model, for checking measured elements
        mc_rows, fac = FM.model_check(HD0, mono, blocks, P, S)
        json.dump(mc_rows, open(os.path.join(R, "processed", "model_check.json"), "w"), indent=1)
        mc = {k: dict(n=sum(r["element"] == k for r in mc_rows), inside=sum(r["inside"] and r["element"] == k for r in mc_rows),
                      largest_error_meV=max([abs(r["error"]) for r in mc_rows if r["element"] == k], default=None),
                      largest_error_used_as_bar_floor_meV=fac.get(k, 0.0)) for k in sorted({r["element"] for r in mc_rows})}
        Hd = FM.build(FILM, {m: dict(E=v["E"]) for m, v in mono.items()}, blocks, S,
                      bar_floor=fac if S.UPDATE_BARS_FROM_MEASUREMENTS else None)
        cert = FM.certify(Hd, S.N_REPORT_STATES)
        gh = gpu_hours(); st["round"] += 1; rnd = st["round"]
        tgt = cert["states"][:S.N_TARGET_STATES]
        met = [window(s) <= S.TARGET_WINDOW_MEV for s in tgt]
        if S.REQUIRE_ORDERING: met.append(all(cert["ordering_certified"][:S.N_TARGET_STATES]))
        rec = dict(round=rnd, time=datetime.datetime.now().isoformat(timespec="seconds"), gpu_hours=gh,
                   measured_film_pairs=Hd["measured_pairs"], measured_film_molecules=Hd["measured_mols"],
                   site_calibration=Hd["site_calibration"], certificate=clean(cert),
                   target=dict(window=S.STOP_WINDOW, target_meV=S.TARGET_WINDOW_MEV, states=S.N_TARGET_STATES, met=met),
                   crystal_check=cc["summary"] if cc else None, model_check=mc, bar_floor_used=Hd["bar_floor"])
        stop = None
        if all(met): stop = "target reached"
        elif gh >= S.GPU_HOURS_CAP: stop = "GPU-hour cap reached"
        elif rnd >= S.MAX_ROUNDS: stop = "round cap reached"
        picks = dict(pairs=[], monomers=[])
        if stop is None:
            wts = [1.0 if (s < S.N_TARGET_STATES and window(cert["states"][s]) > S.TARGET_WINDOW_MEV) else 0.3
                   for s in range(S.N_REPORT_STATES)]
            ps, ms = FM.scores(Hd, cert["eigvecs"], wts, S, mono)
            tot = ps + np.array([max(ms[int(P[n, 0])], 0) + max(ms[int(P[n, 1])], 0) for n in range(len(P))])
            first = [n for n in (S.START_PAIRS if rnd == 1 else []) if n not in Hd["measured_pairs"]]
            order = first + [int(n) for n in np.argsort(-tot) if tot[n] > 0 and int(n) not in first]
            chosen = order[:max(S.PAIRS_PER_ROUND, len(first))]
            need = set()
            for n in chosen:
                i, j = int(P[n, 0]), int(P[n, 1]); need |= {i, j}
                picks["pairs"].append(dict(pair=n, molecules=[i, j], min_heavy_dist_A=float(P[n, 3]),
                                           score_meV=float(tot[n]), why="start set" if n in first else "largest drop of the first-order bound"))
            extra = [int(m) for m in (S.START_MONOMERS if rnd == 1 else [])] + \
                    [int(m) for m in np.argsort(-ms)[:S.MONOMERS_PER_ROUND * 3] if ms[m] > 0]
            for m in extra:
                if m in need or m in mono or len(picks["monomers"]) >= S.MONOMERS_PER_ROUND + (len(S.START_MONOMERS) if rnd == 1 else 0): continue
                need.add(m); picks["monomers"].append(dict(molecule=m, score_meV=float(ms[m]),
                                                           why="calibration set" if m in S.START_MONOMERS and rnd == 1 else "largest drop of the site bar"))
            if rnd == 1 and S.RECHECK_CRYSTAL:
                for j in crystal_jobs(): Q.add(j)
            for n in chosen: Q.add(pair_job(n))
            for m in sorted(need):
                if m not in mono: Q.add(mono_job(m, prio=2 if any(m in (int(P[n, 0]), int(P[n, 1])) for n in chosen) else 4))
            if not Q.pending(): stop = "nothing left that would tighten the bound"
        rec["picks"] = picks; rec["stop"] = stop
        json.dump(rec, open(os.path.join(R, "rounds", f"round_{rnd:02d}.json"), "w"), indent=1, default=float)
        row = dict(round=rnd, gpu_hours=round(gh, 3), film_pairs_measured=len(Hd["measured_pairs"]),
                   film_molecules_measured=len(Hd["measured_mols"]), new_pairs=len(picks["pairs"]), new_monomers=len(picks["monomers"]))
        for s in cert["states"][:S.N_REPORT_STATES]:
            k = s["state"]; kt = s["kato_temple_window"]
            row.update({f"E{k}_eV": round(s["E_meV"] / 1000, 4), f"first_order{k}_meV": round(s["first_order_meV"], 1),
                        f"residual{k}_meV": round(s["residual_meV"], 1), f"upper{k}_eV": round(s["upper_bound_meV"] / 1000, 4),
                        f"kato_temple{k}_eV": f"{kt[0]/1000:.4f}..{kt[1]/1000:.4f}" if kt else "", f"ct_weight{k}": round(s["ct_weight"], 3)})
        write_timeline(row)
        s1 = cert["states"][0]
        log(f"round {rnd}: GPU {gh:.1f} h, {len(Hd['measured_pairs'])} pairs and {len(Hd['measured_mols'])} molecules measured; "
            f"state 1 {s1['E_meV']/1000:.3f} eV, residual window {s1['residual_meV']:.0f} meV, first-order {s1['first_order_meV']:.0f} meV; "
            f"picked {len(picks['pairs'])} pairs and {len(picks['monomers'])} molecules" + (f"; STOP: {stop}" if stop else ""))
        st["stop"] = stop; json.dump(st, open(state_p, "w"), indent=1)
    finish(st)


# ---------------- final package ----------------
DESCR = {"raw/mono": "monomer TDA: geometry, MO coefficients and energies, AO density, X amplitudes, energies, oscillator strengths, "
                     "transition dipoles, Mulliken and Loewdin charges, Loewdin transition and excitation charges, frontier orbital populations",
         "raw/dimer": "pair TDA, same content as raw/mono", "chk": "PySCF SCF checkpoint files", "logs": "full PySCF output per calculation",
         "processed": "diabatized pair blocks, measured monomers, crystal recheck", "rounds": "one file per round: certificate, picks and why",
         "queue": "job records with timings", "slurm": "SLURM scripts and worker output"}


def finish(st):
    rounds = sorted(glob.glob(os.path.join(R, "rounds", "round_*.json")))
    last = json.load(open(rounds[-1]))
    lines = ["# Y6 film CEPS run", "", f"Stopped after round {last['round']}: {st['stop']}.",
             f"GPU hours used: {last['gpu_hours']:.1f}. Film pairs measured: {len(last['measured_film_pairs'])}. "
             f"Film molecules measured: {len(last['measured_film_molecules'])}.", "",
             "| State | E (eV) | first-order (meV) | residual window (meV) | upper bound (eV) | Kato-Temple window (eV) | CT weight |",
             "|---|---|---|---|---|---|---|"]
    for s in last["certificate"]["states"]:
        kt = s["kato_temple_window"]
        lines.append(f"| {s['state']} | {s['E_meV']/1000:.3f} | {s['first_order_meV']:.0f} | {s['residual_meV']:.0f} | "
                     f"{s['upper_bound_meV']/1000:.3f} | {f'{kt[0]/1000:.3f} to {kt[1]/1000:.3f}' if kt else 'gap not certified'} | {s['ct_weight']:.2f} |")
    lines += ["", f"Ordering certified for neighbouring states: {last['certificate']['ordering_certified']}",
              f"Crystal recheck: {last.get('crystal_check')}", "", "Every round: rounds/round_XX.json; summary per round: timeline.csv."]
    open(os.path.join(R, "REPORT.md"), "w").write("\n".join(lines) + "\n")
    man = []
    for p in sorted(glob.glob(os.path.join(R, "**", "*"), recursive=True)):
        if os.path.isdir(p) or p.endswith(".zip"): continue
        rel = os.path.relpath(p, R); h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        man.append(dict(file=rel, bytes=os.path.getsize(p), sha256=h,
                        content=next((v for k, v in DESCR.items() if rel.startswith(k)), "")))
    json.dump(dict(created=datetime.datetime.now().isoformat(timespec="seconds"), files=man), open(os.path.join(R, "MANIFEST.json"), "w"), indent=1)
    z = shutil.make_archive(os.path.join(os.path.dirname(R), f"y6_results_{datetime.date.today():%Y%m%d}"), "zip", R)
    log(f"finished: {st['stop']}. Report {R}/REPORT.md, all data {z}")


if __name__ == "__main__":
    main()
