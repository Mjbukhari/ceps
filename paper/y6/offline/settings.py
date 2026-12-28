"""All settings for the Y6 CEPS run. Change values here only."""

# ---------------- Stopping rule: the certificate decides when the run is finished ----------------
TARGET_WINDOW_MEV = 50.0      # stop once each of the lowest N_TARGET_STATES states has a window half-width at or below this
N_TARGET_STATES = 2           # how many of the lowest film states must meet the target
STOP_WINDOW = "residual"      # which window the target is checked on:
                              #   "residual"    = Theorem 4(iii): a true eigenvalue lies within this distance (rigorous, local)
                              #   "kato_temple" = Theorem 4(iv): two-sided, index-matched window (needs a certified gap)
                              #   "first_order" = the first-order sum (leading term only, not a bound by itself)
REQUIRE_ORDERING = False      # True: also require the Kato-Temple windows of the target states to be disjoint
N_REPORT_STATES = 10          # states reported and used to pick the next calculations
GPU_HOURS_CAP = 50.0          # soft post-round threshold on successful-calculation time, NOT a hard allocation cap
MAX_ROUNDS = 40               # safety cap on rounds

# ---------------- What each round computes ----------------
PAIRS_PER_ROUND = 16          # new film-pair TDDFT calculations per round (their monomers are added automatically)
MONOMERS_PER_ROUND = 32       # extra film-molecule monomer TDDFT calculations per round (cheap)
START_PAIRS = [4268, 5022, 6683, 4618, 3404]          # round 1 pairs (920+921, 1096+1097, 1519+1666, 996+997, 724+726)
START_MONOMERS = [1923, 1934, 2136, 2137, 3992, 3993] # round 1 extra monomers (site-energy calibration set)
RECHECK_CRYSTAL = True        # round 1 also reruns the 4 crystal molecules and 10 crystal pairs and compares with the paper's values

# ---------------- Level of theory (same as the paper) ----------------
XC = "camb3lyp"; OMEGA = 0.10; BASIS = "6-31g"
N_MONO_STATES = 4
N_DIMER_STATES = 12           # paper used 10; 12 captures the CT diabats better at little extra cost
GRID_LEVEL = 2; CONV_TOL = 1e-8; TD_CONV_TOL = 1e-5
DENSITY_FIT = False           # direct SCF, as in the paper

# ---------------- Error bars of measured (TDDFT) elements, meV ----------------
EPS_MEAS = dict(site=5.0, shift=10.0, intra=10.0, J=5.0, lect=5.0, ct=25.0, ct_lowcap=60.0, ctct=10.0)
CAP_MIN_LE = 0.80             # diabatization: LE states captured below this keep the model value
CAP_MIN_CT = 0.70             # CT states captured below this keep the model value
CAP_GOOD_CT = 0.90            # CT states captured at or above this get EPS_MEAS["ct"], else EPS_MEAS["ct_lowcap"]
UPDATE_BARS_FROM_MEASUREMENTS = True   # every measured element is checked against the model; the largest model error of
                                       # each kind becomes the smallest allowed bar for every unmeasured element of that kind
SITE_CAL_MIN_MOLECULES = 5    # unmeasured molecules use the offset and held-out max bar from all measured film molecules

# ---------------- Cluster (Unity) ----------------
GPU_PARTITION = "uri-gpu"     # or "gpu" / "gpu-preempt" (64 GPUs per group, preempt jobs can be killed after 2 h)
GPU_CONSTRAINT = "a100-80g|h100"
N_GPU_WORKERS = 12            # GPU jobs running at once (uri-gpu allows 16 GPUs per PI group, shared with the group)
GPU_WORKER_HOURS = 24         # wall-time limit of each GPU worker job
CPUS_PER_GPU = 8
MEM_PER_GPU_GB = 100

# ---------------- Quick test mode (Y6_TEST=1): tiny basis, one pair, two rounds; not for results ----------------
import os as _os
if _os.environ.get("Y6_TEST") == "1":
    BASIS = "sto-3g"; GRID_LEVEL = 0; N_MONO_STATES = 3; N_DIMER_STATES = 6; TD_CONV_TOL = 1e-4; CONV_TOL = 1e-7
    START_PAIRS = [4268]; START_MONOMERS = []; PAIRS_PER_ROUND = 1; MONOMERS_PER_ROUND = 1; MAX_ROUNDS = 2
    RECHECK_CRYSTAL = False; N_REPORT_STATES = 4; SITE_CAL_MIN_MOLECULES = 99; MEM_PER_GPU_GB = 14; DENSITY_FIT = True
